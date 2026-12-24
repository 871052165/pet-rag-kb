"""Two-stage retrieval (dense embedding + rerank) against the local Qdrant KB.

Usage:
  python -m pet_rag.query_kb "小狗皮肤发红脱毛怎么办"
  python -m pet_rag.query_kb "小狗皮肤发红" --image ./pet.jpg
"""
import argparse
import gc
import time

import torch
from qdrant_client import QdrantClient

from . import config
from .img_util import thumb
from .models import load_embedder, load_reranker


def release(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def search(query, image=None, top_k=5, recall=30, rerank=True):
    t0 = time.time()
    model = load_embedder()
    doc = {"text": query}
    if image:
        t = thumb(image)
        if t:
            doc["image"] = t
    qv = model.process([doc]).cpu().numpy()[0].tolist()
    release(model)

    client = QdrantClient(path=config.KB_DIR)
    hits = client.query_points(config.COLLECTION, query=qv, limit=recall, with_payload=True).points
    if rerank and hits:
        ce = load_reranker()
        texts = [h.payload.get("text", h.payload.get("question", "")) for h in hits]
        scores = ce.predict([(query, t) for t in texts], batch_size=8)
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))
        release(ce)
        hits = [(hits[i], float(scores[i])) for i in order[:top_k]]
    else:
        hits = [(h, h.score) for h in hits[:top_k]]

    print(f"elapsed={time.time()-t0:.1f}s  hits={len(hits)}")
    for idx, (h, score) in enumerate(hits, 1):
        p = h.payload
        print(f"\n[{idx}] score={score:.4f}  source={p.get('source')}  lang={p.get('lang')}  animal={p.get('animal_type','')}")
        if p.get("disease"):
            print(f"    疾病: {p['disease']}  类型: {p.get('q_type','')}")
        if p.get("question"):
            print(f"    Q: {p['question'][:300]}")
        if p.get("answer"):
            print(f"    A: {p['answer'][:400]}")
        else:
            print(f"    TEXT: {p.get('text','')[:400]}")
        if p.get("image_path"):
            print(f"    IMG: {p['image_path']}")
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--image", default=None)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--recall", type=int, default=30)
    ap.add_argument("--no-rerank", action="store_true")
    a = ap.parse_args()
    search(" ".join(a.query), image=a.image, top_k=a.top_k, recall=a.recall, rerank=not a.no_rerank)
