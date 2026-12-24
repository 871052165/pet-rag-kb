"""Model loading helpers.

Uses the official Qwen3-VL-Embedding-2B `scripts/qwen3_vl_embedding.py`
implementation (Qwen3VLEmbedder) instead of sentence-transformers, because
sentence-transformers maps Qwen3VLForConditionalGeneration to Qwen3VLModel and
mismatches the `model.` weight prefix, producing randomly initialized outputs.

The model repository itself is NOT bundled; download it from ModelScope or
Hugging Face and point PET_RAG_MODEL_DIR / PET_RAG_RERANK_DIR at it.
"""
import sys
import torch

from . import config


def load_embedder():
    if not config.MODEL_DIR:
        raise RuntimeError("Set PET_RAG_MODEL_DIR to your Qwen3-VL-Embedding-2B directory")
    if config.MODEL_DIR not in sys.path:
        sys.path.insert(0, config.MODEL_DIR)
    from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
    return Qwen3VLEmbedder(
        model_name_or_path=config.MODEL_DIR,
        torch_dtype=torch.float16 if config.FP16 else torch.float32,
    )


def load_reranker():
    if not config.RERANK_DIR:
        raise RuntimeError("Set PET_RAG_RERANK_DIR to your Qwen3-Reranker-0.6B directory")
    from sentence_transformers import CrossEncoder
    return CrossEncoder(
        config.RERANK_DIR,
        model_kwargs={"torch_dtype": torch.float16 if config.FP16 else torch.float32},
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
