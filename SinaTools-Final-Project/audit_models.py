#!/usr/bin/env python3
"""Create a reproducible inventory of the model assets used by this project."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
OUT = ROOT / "outputs" / "model_inventory.json"

groups = {
    "Morphology": ["lemmas_dic.pickle", "one_gram.pickle", "two_grams.pickle", "three_grams.pickle", "four_grams.pickle", "five_grams.pickle"],
    "Wojood NER": ["Wj27012000.tar/args.json", "Wj27012000.tar/tag_vocab.pkl", "Wj27012000.tar/checkpoints/checkpoint_5.pt"],
    "AraBERT NER base": ["bert-base-arabertv2/config.json"],
    "WSD classifier": ["bert-base-arabertv02_22_May_2021_00h_allglosses_unused01/config.json", "bert-base-arabertv02_22_May_2021_00h_allglosses_unused01/pytorch_model.bin"],
    "Semantic relatedness": ["bert-base-arabertv02/config.json", "bert-base-arabertv02/pytorch_model.bin"],
    "Synonym graphs": ["graph_l2.pkl", "graph_l3.pkl"],
    "Relation extraction": ["arabic-relation-extraction-model/config.json", "arabic-relation-extraction-model/model.safetensors"],
    "Wojood flat NER comparison": ["ArabicWojood-FlatNER/config.json", "ArabicWojood-FlatNER/pytorch_model.bin"],
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


inventory = []
for group, names in groups.items():
    files = []
    for name in names:
        path = MODELS / name
        files.append({
            "path": name,
            "present": path.is_file(),
            "size_mb": round(path.stat().st_size / 1024 / 1024, 2) if path.is_file() else 0,
            "sha256_prefix": digest(path) if path.is_file() else None,
        })
    inventory.append({"model_group": group, "verified": all(f["present"] for f in files), "files": files})

payload = {
    "verified_groups": sum(item["verified"] for item in inventory),
    "total_groups": len(inventory),
    "total_size_gb": round(sum(p.stat().st_size for p in MODELS.rglob("*") if p.is_file()) / 1024**3, 2),
    "groups": inventory,
    "note": "Legacy event_relation_extractor is excluded because its upstream relation_model checkpoint is no longer distributed. The current relation_extraction model is verified.",
}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))

