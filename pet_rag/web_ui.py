"""Local Web UI for the pet RAG KB. Zero web-framework dependencies (stdlib http.server).

Start:
  python -m pet_rag.web_ui --port 8765   # then open http://127.0.0.1:8765

Bound to 127.0.0.1 only; /image restricts file access to PET_RAG_IMG_ROOT.
"""
import argparse
import json
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from qdrant_client import QdrantClient

from . import config
from .models import load_embedder, load_reranker

EMBEDDERS = None

HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>宠物问诊知识库</title>
<style>
body{font-family:system-ui,sans-serif;max-width:960px;margin:32px auto;padding:0 20px;background:#fafafa;color:#222}
h1{font-size:20px;font-weight:600;margin:0 0 6px}
p.sub{color:#666;font-size:13px;margin:0 0 20px}
form{display:flex;gap:8px;flex-wrap:wrap}
input[type=text]{flex:1;min-width:280px;padding:10px 12px;border:1px solid #ddd;border-radius:8px;font-size:14px}
button{padding:10px 18px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-size:14px;cursor:pointer}
label{font-size:12px;color:#555;display:flex;align-items:center;gap:4px}
.card{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:14px 16px;margin:12px 0}
.card .meta{font-size:12px;color:#666;display:flex;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.badge{background:#eef2ff;color:#3730a3;padding:2px 7px;border-radius:5px}
.q{font-weight:600;font-size:14px;margin:4px 0}
.a{font-size:13px;line-height:1.65;color:#333;white-space:pre-wrap}
img.thumb{max-width:160px;max-height:160px;border-radius:6px;border:1px solid #eee;margin-top:8px}
#status{font-size:12px;color:#888;margin-top:10px}
</style></head><body>
<h1>宠物问诊知识库 · Qwen3-VL-Embedding-2B + Qdrant</h1>
<p class="sub" id="info">加载中...</p>
<form id="f">
<input type="text" id="q" placeholder="例如：小狗皮肤发红、脱毛，可能是什么病？" autofocus>
<label><input type="checkbox" id="rr" checked> 重排</label>
<button type="submit">检索</button>
</form>
<div id="status"></div><div id="out"></div>
<script>
const info=document.getElementById('info'), out=document.getElementById('out'), st=document.getElementById('status');
fetch('/api/info').then(r=>r.json()).then(d=>info.textContent=`向量库: ${d.points} 条 | 模型: Qwen3-VL-Embedding-2B + Qwen3-Reranker-0.6B`);
document.getElementById('f').onsubmit=async e=>{
 e.preventDefault(); const q=document.getElementById('q').value.trim(); if(!q)return;
 st.textContent='检索中...'; out.innerHTML='';
 const t=Date.now();
 const r=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({query:q,rerank:document.getElementById('rr').checked})});
 const d=await r.json(); st.textContent=`耗时 ${((Date.now()-t)/1000).toFixed(1)}s · ${d.hits.length} 条结果`;
 if(d.error){st.textContent=d.error;return;}
 out.innerHTML=d.hits.map((h,i)=>{
  const p=h.payload||{};
  const img=p.image_path?`<img class="thumb" src="/image?path=${encodeURIComponent(p.image_path)}">`:'';
  return `<div class="card"><div class="meta"><span class="badge">#${i+1}</span>
   <span>score ${h.score.toFixed(3)}</span><span>${p.source||''}</span><span>${p.lang||''}</span>
   <span>${p.animal_type||''}</span>${p.disease?`<span>疾病: ${p.disease}</span>`:''}</div>
   ${p.question?`<div class="q">Q: ${esc(p.question)}</div>`:''}
   <div class="a">${esc(p.answer||p.text||'')}</div>${img}</div>`;
 }).join('');
};
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
</script></body></html>"""


def load_models():
    t0 = time.time()
    emb = load_embedder()
    rr = load_reranker()
    print(f"models loaded in {time.time()-t0:.1f}s; GPU GB={torch.cuda.memory_allocated()/1073741824:.2f}", flush=True)
    return emb, rr, QdrantClient(path=config.KB_DIR)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path)
        if path.path == "/" or path.path == "/index.html":
            return self.send(200, HTML, "text/html; charset=utf-8")
        if path.path == "/api/info":
            try:
                n = EMBEDDERS[2].count(config.COLLECTION).count
                return self.send(200, json.dumps({"points": n, "collection": config.COLLECTION}))
            except Exception as e:
                return self.send(500, json.dumps({"error": str(e)}))
        if path.path == "/image":
            qs = urllib.parse.parse_qs(path.query)
            fp = (qs.get("path") or [""])[0]
            full = os.path.abspath(fp)
            root = os.path.abspath(config.IMG_ROOT)
            try:
                allowed = os.path.commonpath([full, root]) == root
            except ValueError:
                allowed = False
            if not allowed or not os.path.isfile(full):
                return self.send(404, "not found", "text/plain")
            ext = os.path.splitext(full)[1].lower()
            ct = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png" if ext == ".png" else "application/octet-stream"
            with open(full, "rb") as f:
                return self.send(200, f.read(), ct)
        return self.send(404, "not found", "text/plain")

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/search":
            return self.send(404, "{}")
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            q = (body.get("query") or "").strip()
            do_rr = bool(body.get("rerank", True))
            emb, rr, client = EMBEDDERS
            qv = emb.process([{"text": q}]).cpu().numpy()[0].tolist()
            hits = client.query_points(config.COLLECTION, query=qv, limit=30, with_payload=True).points
            if do_rr and hits:
                texts = [h.payload.get("text", "") for h in hits]
                scores = rr.predict([(q, t) for t in texts], batch_size=8)
                order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))[:5]
                res = [{"score": float(scores[i]), "payload": hits[i].payload} for i in order]
            else:
                res = [{"score": h.score, "payload": h.payload} for h in hits[:5]]
            return self.send(200, json.dumps({"hits": res}, ensure_ascii=False))
        except Exception as e:
            return self.send(500, json.dumps({"error": str(e)}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    EMBEDDERS = load_models()
    print(f"Web UI: http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
