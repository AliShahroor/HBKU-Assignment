#!/usr/bin/env python3
"""Make SinaTools 1.0.9 use this project's model directory and local relation model."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.find_spec("sinatools")
if spec is None or spec.submodule_search_locations is None:
    raise SystemExit("SinaTools is not installed. Run setup.sh first.")
PKG = Path(next(iter(spec.submodule_search_locations)))

downloader = PKG / "DataDownload" / "downloader.py"
text = downloader.read_text(encoding="utf-8")
if "SINATOOLS_DATA_DIR" not in text:
    old = "home = str(Path.home())\n"
    new = (
        "custom_path = os.environ.get('SINATOOLS_DATA_DIR')\n"
        "    if custom_path:\n"
        "        return str(Path(custom_path).expanduser().resolve())\n"
        "    home = str(Path.home())\n"
    )
    text = text.replace(old, new, 1)
    downloader.write_text(text, encoding="utf-8")

relations = PKG / "relations" / "__init__.py"
relations.write_text('''from sinatools.DataDownload import downloader
import os
from transformers import pipeline

path = downloader.get_appdatadir()
pipe = None  # Legacy event model is no longer distributed by the upstream server.
model_path = os.path.join(path, "arabic-relation-extraction-model")
pipe_relations = pipeline(
    "text-classification", model=model_path, tokenizer=model_path,
    device=-1, top_k=None, truncation=True, max_length=128
)
''', encoding="utf-8")

ner_args = ROOT / "models" / "Wj27012000.tar" / "args.json"
if ner_args.exists():
    config = json.loads(ner_args.read_text(encoding="utf-8"))
    local_bert = str((ROOT / "models" / "bert-base-arabertv2").resolve())
    config["network_config"]["kwargs"]["bert_model"] = local_bert
    config["data_config"]["kwargs"]["bert_model"] = local_bert
    ner_args.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Compatibility patch applied to {PKG}")

