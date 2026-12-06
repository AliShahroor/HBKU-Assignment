#!/usr/bin/env python3
"""Run small sanity experiments that test model behavior, not only installation."""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["SINATOOLS_DATA_DIR"] = str(ROOT / "models")
os.environ["HF_HOME"] = str(ROOT / "tmp" / "huggingface")
OUT = ROOT / "outputs" / "extra_experiments.json"

import torch

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
results = {"runtime": {"python": platform.python_version(), "torch": torch.__version__, "accelerator_available": device}}

from sinatools.semantic_relatedness.compute_relatedness import get_similarity_score

pairs = [
    ("same_topic", "تدور الأرض حول الشمس", "تتحرك الأرض في مدارها حول الشمس"),
    ("related_topic", "يدرس الطالب اللغة العربية", "تتعلم الطالبة قواعد اللغة"),
    ("different_topic", "تدور الأرض حول الشمس", "أعد الطاهي وجبة في المطبخ"),
]
semantic = []
for label, first, second in pairs:
    start = time.perf_counter()
    score = get_similarity_score(first, second)
    semantic.append({"label": label, "score": round(score, 4), "seconds": round(time.perf_counter() - start, 3)})
results["semantic_contrast"] = semantic
results["semantic_expected_order"] = semantic[0]["score"] > semantic[2]["score"]

main = json.loads((ROOT / "outputs" / "all_results.json").read_text(encoding="utf-8"))
morph = main["morphology"]["output"]
results["morphology_coverage"] = {
    "tokens": len(morph),
    "tokens_with_qabas_id": sum(int(item.get("lemma_id", 0)) != 0 for item in morph),
    "coverage": round(sum(int(item.get("lemma_id", 0)) != 0 for item in morph) / len(morph), 3),
}
ner = main["named_entity_recognition"]["output"]["nested"]
results["ner_sanity"] = {
    "person_detected": any("PERS" in item["tags"] for item in ner),
    "place_detected": any("GPE" in item["tags"] or "LOC" in item["tags"] for item in ner),
    "date_detected": any("DATE" in item["tags"] for item in ner),
}
relations = main["relation_extraction"]["output"]["relations"]
results["relation_sanity"] = {
    "intended_birth_place_found": any(item[1] == "birth_place" for item in relations),
    "number_of_hypotheses": len(relations),
    "human_review_required": True,
}

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(results, ensure_ascii=False, indent=2))

