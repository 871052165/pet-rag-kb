"""Runtime configuration via environment variables (no hardcoded local paths).

Copy .env.example to .env and fill in your own paths, or export the variables
before running. All paths are local-only; nothing is uploaded by this project.
"""
import os

ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
if os.path.isfile(ENV_FILE):
    with open(ENV_FILE, encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))


def _req(name, default=""):
    return os.environ.get(name, default)


MODEL_DIR = _req("PET_RAG_MODEL_DIR", "")
RERANK_DIR = _req("PET_RAG_RERANK_DIR", "")
KB_DIR = _req("PET_RAG_KB_DIR", "./qdrant_data")
DATA_DIR = _req("PET_RAG_DATA_DIR", "")
IMG_ROOT = _req("PET_RAG_IMG_ROOT", DATA_DIR or os.path.abspath("./data"))
THUMB_DIR = _req("PET_RAG_THUMB_DIR", os.path.join(KB_DIR, "thumbs"))
COLLECTION = _req("PET_RAG_COLLECTION", "pet_knowledge")
DIM = int(_req("PET_RAG_DIM", "2048"))
FP16 = _req("PET_RAG_FP16", "1") != "0"
INSTRUCT = "Represent the user's pet health question or veterinary knowledge for retrieval."
