"""Build a local Qdrant vector KB from locally downloaded pet datasets.

Usage:
  python -m pet_rag.build_kb --recreate --limit 3000 --sources petqa_zh_vl,petqa_zh_text,mxode_zh
  python -m pet_rag.build_kb --with-images          # also encode images (~20s/item on RTX 2070)

By default only text is encoded and the case image path is kept in payload;
the Web UI serves it on demand. This avoids the ViT bottleneck on 8GB GPUs.
"""
import argparse
import time

import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from . import config
from .adapters import ADAPTERS, DEFAULT_SOURCES
from .img_util import thumb
from .models import load_embedder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--text-only", action="store_true", help="alias of text-only encoding (default)")
    ap.add_argument("--with-images", action="store_true", help="encode images too (~20s/item on RTX 2070)")
    ap.add_argument("--limit", type=int, default=0, help="per-source cap")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sources", default=DEFAULT_SOURCES)
    args = ap.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    unknown = [s for s in sources if s not in ADAPTERS]
    if unknown:
        raise SystemExit(f"Unknown source(s): {unknown}. Available: {list(ADAPTERS)}")

    print("Loading embedding model...", flush=True)
    t0 = time.time()
    model = load_embedder()
    print(f"Model loaded in {time.time()-t0:.1f}s", flush=True)
    if torch.cuda.is_available():
        print("GPU mem allocated GB:", round(torch.cuda.memory_allocated() / 1073741824, 2), flush=True)

    client = QdrantClient(path=config.KB_DIR)
    if args.recreate or not client.collection_exists(config.COLLECTION):
        if client.collection_exists(config.COLLECTION):
            client.delete_collection(config.COLLECTION)
        client.create_collection(
            config.COLLECTION,
            vectors_config=VectorParams(size=config.DIM, distance=Distance.COSINE),
        )
        print("Created collection", config.COLLECTION, flush=True)

    existing = client.count(config.COLLECTION).count
    print("Existing points:", existing, flush=True)

    next_id = existing
    buf_docs, buf_meta = [], []
    total = 0

    def flush():
        nonlocal next_id, buf_docs, buf_meta, total
        if not buf_docs:
            return
        if not args.with_images:
            buf_docs = [{"text": d["text"]} for d in buf_docs]
        else:
            for d in buf_docs:
                if d.get("image"):
                    t = thumb(d["image"])
                    if t:
                        d["image"] = t
                    else:
                        d.pop("image", None)
        try:
            vecs = model.process(buf_docs).cpu().numpy()
        except Exception as e:
            print("  batch encode failed, fallback one-by-one:", str(e)[:160], flush=True)
            vecs = []
        if len(vecs) != len(buf_docs):
            keep_d, keep_m, vecs = [], [], []
            for d, m in zip(buf_docs, buf_meta):
                try:
                    vecs.append(model.process([d]).cpu().numpy()[0])
                    keep_d.append(d)
                    keep_m.append(m)
                except Exception as e:
                    print("  skip bad item:", str(e)[:120], flush=True)
            buf_docs, buf_meta = keep_d, keep_m
        if not buf_docs:
            return
        pts = [PointStruct(id=next_id + i, vector=vecs[i].tolist(),
                           payload={**buf_meta[i], "text": buf_docs[i]["text"][:3000]})
               for i in range(len(buf_docs))]
        client.upsert(config.COLLECTION, points=pts)
        next_id += len(pts)
        total += len(pts)
        print(f"  indexed +{len(pts)} (total={total}) last={buf_meta[-1]['source']}", flush=True)
        buf_docs, buf_meta = [], []

    for s in sources:
        print(f"=== source: {s}", flush=True)
        cnt = 0
        for doc, payload in ADAPTERS[s](limit=args.limit or None):
            if args.text_only:
                doc = {"text": doc["text"]}
            buf_docs.append(doc)
            buf_meta.append(payload)
            cnt += 1
            if len(buf_docs) >= args.batch * 4:
                flush()
        flush()
        print(f"=== done {s}: {cnt} items", flush=True)

    print(f"FINAL points={client.count(config.COLLECTION).count} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
