"""Adapters that map locally downloaded datasets into {text, image} + metadata.

This module contains ONLY field-mapping code. No dataset content, translations,
images, or embeddings are bundled with this repository.

Each adapter yields (doc, payload) where:
  doc     = {"text": str, "image": optional[str]}   # fed to the embedding model
  payload = dict                                     # stored in Qdrant payload

License reminder: check the license of each dataset before indexing or
deploying. In particular, humane-lab/PetQA is CC BY-NC-ND 4.0 (non-commercial,
no derivatives) and Mxode/Chinese-QA-AFAF is CC BY-SA 4.0. See NOTICE.
"""
import json
import os
import re

from . import config
from .img_util import valid_image


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _petqa_path(*parts):
    return os.path.join(config.DATA_DIR, "humane-lab", "PetQA", "data", *parts)


def iter_petqa_zh_image(limit=None):
    """PetQA TEXT_w_IMAGE Chinese test split, keeping the case image path."""
    base = _petqa_path("TEXT_w_IMAGE")
    imgdir = os.path.join(base, "images")
    for i, x in enumerate(jload(os.path.join(base, "test_translated_zh.json"))):
        if limit and i >= limit:
            break
        q, a = (x.get("question_zh") or "").strip(), (x.get("gold_answer_zh") or "").strip()
        if not q or not a:
            continue
        img = os.path.join(imgdir, str(x.get("image", "")) + ".jpg")
        if not valid_image(img):
            img = None
        text = f"宠物类型：{x.get('animal_type','')}\n宠主问题：{q}\n兽医回答：{a}"
        yield {"text": text, "image": img}, {
            "source": "PetQA-zh-VL", "lang": "zh", "modality": "image+text" if img else "text",
            "question": q, "answer": a, "animal_type": x.get("animal_type", ""),
            "disease": x.get("gold_disease", ""), "q_type": x.get("gold_question_type", ""),
            "image_path": img or "", "q_id": x.get("q_id"),
        }


def iter_petqa_zh_text(limit=None):
    """PetQA TEXT_ONLY Chinese test split (text only)."""
    base = _petqa_path("TEXT_ONLY")
    for i, x in enumerate(jload(os.path.join(base, "test_translated_zh.json"))):
        if limit and i >= limit:
            break
        q, a = (x.get("question_zh") or "").strip(), (x.get("gold_answer_zh") or "").strip()
        if not q or not a:
            continue
        yield {"text": f"宠物类型：{x.get('animal_type','')}\n宠主问题：{q}\n兽医回答：{a}"}, {
            "source": "PetQA-zh-Text", "lang": "zh", "modality": "text",
            "question": q, "answer": a, "animal_type": x.get("animal_type", ""),
            "disease": x.get("gold_disease", ""), "q_type": x.get("gold_question_type", ""),
            "image_path": "", "q_id": x.get("q_id"),
        }


def iter_petqa_ko(limit=None):
    """PetQA TEXT_w_IMAGE Korean train+validation splits (image+text)."""
    base = _petqa_path("TEXT_w_IMAGE")
    imgdir = os.path.join(base, "images")
    for fn in ["train.json", "validation.json"]:
        for i, x in enumerate(jload(os.path.join(base, fn))):
            if limit and i >= limit:
                break
            q, a = (x.get("question") or "").strip(), (x.get("gold_answer") or "").strip()
            if not q or not a:
                continue
            img = os.path.join(imgdir, str(x.get("image", "")) + ".jpg")
            if not valid_image(img):
                img = None
            yield {"text": f"반려동물: {x.get('animal_type','')}\n질문: {q}\n수의사 답변: {a}", "image": img}, {
                "source": "PetQA-ko-VL", "lang": "ko", "modality": "image+text" if img else "text",
                "question": q, "answer": a, "animal_type": x.get("animal_type", ""),
                "disease": x.get("gold_disease", ""), "image_path": img or "", "q_id": x.get("q_id"),
            }


def iter_stackexchange(limit=None):
    """stackexchange_pets Parquet (instruction / completion), text only."""
    import pyarrow.parquet as pq
    p = os.path.join(config.DATA_DIR, "mlfoundations-dev", "stackexchange_pets",
                     "data", "train-00000-of-00001.parquet")
    t = pq.read_table(p)
    for i, row in enumerate(t.to_pylist()):
        if limit and i >= limit:
            break
        q = (row.get("instruction") or "").strip()
        a = (row.get("completion") or "").strip()
        if not q or not a:
            continue
        yield {"text": f"Pet question: {q}\nAnswer: {a}"}, {
            "source": "StackExchange-Pets", "lang": "en", "modality": "text",
            "question": q[:2000], "answer": a[:4000], "image_path": "",
        }


def iter_mxode_zh(limit=None, keyword_limit=30000):
    """Chinese agriculture/animal-husbandry QA, keyword-filtered for pets."""
    import pyarrow.parquet as pq
    p = os.path.join(config.DATA_DIR, "Mxode",
                     "Chinese-QA-Agriculture_Forestry_Animal_Husbandry_Fishery",
                     "Chinese-QA-AFAF-train-v2.parquet")
    pat = re.compile(r"宠物|猫|狗|犬|兽医|狗狗|猫咪|饲养|疫苗|驱虫|绝育|皮肤病|猫粮|狗粮|幼犬|幼猫|症状")
    pf = pq.ParquetFile(p)
    n = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=["prompt", "response"]).to_pylist()
        for row in rows:
            q, a = (row.get("prompt") or "").strip(), (row.get("response") or "").strip()
            if not q or not a:
                continue
            if not pat.search(q) and not pat.search(a[:300]):
                continue
            yield {"text": f"问题：{q}\n回答：{a}"}, {
                "source": "Mxode-zh-pet", "lang": "zh", "modality": "text",
                "question": q[:2000], "answer": a[:4000], "image_path": "",
            }
            n += 1
            if limit and n >= limit:
                return
            if n >= keyword_limit:
                return


def iter_dogs_kb(limit=None):
    """Everything_about_dogs JSON chunked into ~1200-char passages."""
    p = os.path.join(config.DATA_DIR, "SparkleDark", "Everything_about_dogs",
                     "everything_about_dogs_without_embeddings.json")
    if not os.path.exists(p):
        return
    d = jload(p)
    items = d if isinstance(d, list) else list(d.values())
    for i, x in enumerate(items):
        if limit and i >= limit:
            break
        if isinstance(x, str):
            text = x
        elif isinstance(x, dict):
            text = " ".join(str(v) for v in x.values() if isinstance(v, str))
        else:
            continue
        text = text.strip()
        for off in range(0, len(text), 1200):
            chunk = text[off:off + 1200]
            if len(chunk) < 60:
                continue
            yield {"text": chunk}, {"source": "EverythingAboutDogs", "lang": "en", "modality": "text", "image_path": ""}


ADAPTERS = {
    "petqa_zh_vl": iter_petqa_zh_image,
    "petqa_zh_text": iter_petqa_zh_text,
    "petqa_ko": iter_petqa_ko,
    "stackexchange": iter_stackexchange,
    "mxode_zh": iter_mxode_zh,
    "dogs_kb": iter_dogs_kb,
}

DEFAULT_SOURCES = "petqa_zh_vl,petqa_zh_text,mxode_zh"
