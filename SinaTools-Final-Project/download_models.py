#!/usr/bin/env python3
"""Download the official SinaTools model assets from current Hugging Face repos."""
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


def file(repo: str, name: str) -> None:
    print(f"Downloading {repo}/{name}", flush=True)
    hf_hub_download(repo_id=repo, filename=name, local_dir=MODELS)


def core() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    file("TymaaHammouda/testing_lemmatizer_model", "lemmas_dic.pickle")
    for name in ("one_gram.pickle", "two_grams.pickle", "three_grams.pickle", "four_grams.pickle", "five_grams.pickle"):
        file("SinaLab/ArabGlossBERT", name)
    for name in ("graph_l2.pkl", "graph_l3.pkl"):
        file("SinaLab/synonyms_models", name)
    snapshot_download(
        repo_id="SinaLab/Wojood_model", local_dir=MODELS,
        allow_patterns=["Wj27012000.tar/args.json", "Wj27012000.tar/tag_vocab.pkl", "Wj27012000.tar/checkpoints/*"],
    )
    snapshot_download(
        repo_id="aubmindlab/bert-base-arabertv2",
        local_dir=MODELS / "bert-base-arabertv2",
    )


def transformer_models() -> None:
    snapshot_download(
        repo_id="SinaLab/ArabGlossBERT", local_dir=MODELS,
        allow_patterns=["bert-base-arabertv02/*", "bert-base-arabertv02_22_May_2021_00h_allglosses_unused01/*"],
    )
    snapshot_download(
        repo_id="aaljabari/arabic-relation-extraction-model",
        local_dir=MODELS / "arabic-relation-extraction-model",
    )
    snapshot_download(
        repo_id="SinaLab/ArabicWojood-FlatNER",
        local_dir=MODELS / "ArabicWojood-FlatNER",
        allow_patterns=["args.json", "config.json", "tokenizer*", "special_tokens_map.json", "vocab.txt", "pytorch_model.bin", "README.md"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-only", action="store_true", help="Skip WSD, semantic, and relation transformer models")
    args = parser.parse_args()
    core()
    if not args.core_only:
        transformer_models()
    print(f"Models ready in: {MODELS}")

