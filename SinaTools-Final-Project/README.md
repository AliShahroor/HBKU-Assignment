# SinaTools Final Project

This folder demonstrates a local installation of SinaTools and runs representative Arabic NLP examples for morphology, nested and flat named-entity recognition, relation extraction, word-sense disambiguation, synonym generation, semantic relatedness, tokenization, corpus preparation, Jaccard similarity, and diacritic comparison.

## Reproduce the project

Requirements: macOS or Linux, Python 3.11, about 12 GB of free disk space, and an internet connection for the first model download.

```bash
cd /absolute/path/to/SinaTools_Final_Project
chmod +x setup.sh
./setup.sh
./.venv/bin/python run_all_modules.py | tee outputs/run.log
./.venv/bin/python audit_models.py
./.venv/bin/python run_extra_experiments.py
./.venv/bin/python run_complete_coverage.py
./.venv/bin/python build_mini_knowledge_graph.py
./.venv/bin/python konooz_inspired_experiment.py nested
./.venv/bin/python konooz_inspired_experiment.py flat
./.venv/bin/python konooz_inspired_experiment.py score
```

The generated results are stored in `outputs/all_results.json`. The file `outputs/annotator_ready.csv` is a token-level corpus table that can be given to annotators or extended with manual annotation columns.

`audit_models.py` verifies the required local checkpoints by file presence, size, and a short SHA-256 fingerprint. `run_extra_experiments.py` goes beyond a simple installation check: it compares semantic-relatedness scores for same-topic, related-topic, and unrelated sentence pairs; measures morphology dictionary coverage; and checks that NER and relation extraction recover the expected entity categories and relation.

`run_complete_coverage.py` creates a full capability matrix. It tests preprocessing, Arabic normalization, punctuation and Latin removal, Buckwalter transliteration and round-trip conversion, sentence and word tokenization, Jaccard/intersection/union operations, diacritic implication, duplicate similarity, corpus validation, directory tokenization, every morphology output mode, all-candidate morphology, multiword lemmas, nested and flat NER, corpus-level NER export, WSD, synonyms, semantic relatedness, and current relation extraction. The retired legacy event-relation checkpoint is listed explicitly as unavailable upstream.

`build_mini_knowledge_graph.py` shows one downstream use of the annotations. It converts token-to-lemma links and a manually reviewed relation prediction into JSON, node/edge CSV files, and Graphviz DOT format. Extra relation hypotheses are not silently accepted; only the contextually supported `birth_place` edge is retained.

## Model coverage and GPU use

The project exercises all seven current major model groups used in the original report and adds SinaLab's separate flat Wojood NER checkpoint for comparison. It does not claim that every historical SinaTools command is available: the legacy event-relation extractor depends on an old `relation_model` checkpoint that is no longer distributed by its upstream server. The current relation-extraction model is installed and tested.

The experiment script detects CUDA, Apple MPS, or CPU and records the available accelerator. SinaTools 1.0.9 initializes several public pipelines on CPU internally, so a GPU mainly helps when adapting or batching the underlying Transformer models. No retraining is required by the professor's stated instructions; the modelling requirement was to download and demonstrate the provided models.

## Konooz-inspired experiment

Professor Mustafa Jarrar co-authored **Konooz: Multi-domain Multi-dialect Corpus for Named Entity Recognition** (ACL 2025), which studies NER robustness across 16 dialects and 10 domains. This project includes a deliberately small follow-up experiment covering the same ten domain names in MSA and Palestinian Arabic. It compares the nested Wojood model exposed through SinaTools with SinaLab's separate flat Wojood checkpoint.

The 20 sentences and 33 expected entity mentions are stored in `experiments/konooz_inspired_cases.json`. The metric is strict mention-type recall: every token in a manually specified mention must receive the expected entity type. Results are stored in `outputs/konooz_inspired_results.json`.

This experiment is **not** the official Konooz benchmark and does not reproduce the paper's F1 scores. The official corpus contains approximately 777K tokens and requires an institutional access request. This small set is intended as a transparent demonstration of cross-domain and cross-dialect error analysis.

Paper: https://aclanthology.org/2025.findings-acl.382/

## Why a separate downloader is included

SinaTools 1.0.9 still contains several retired Birzeit download URLs. `download_models.py` retrieves the corresponding current official model files from SinaLab repositories on Hugging Face. `apply_compatibility_patch.py` makes the installed package use the project-local `models` directory and the current relation-extraction model. The large `models` directory and local virtual environment are deliberately excluded from the portable ZIP and can be recreated by `setup.sh`.

## Change the examples

Edit the Arabic sentences in `input_texts/*.txt` and the short examples in `run_all_modules.py`, then rerun the program. Every module is wrapped separately, so one failed model does not erase the outputs produced by the other modules.

## Submission contents

- `SinaTools_Final_Project_Report.pdf`: concise evidence of installation, model setup, examples, and outputs.
- Source code and input texts.
- `outputs/`: machine-readable results and an annotator-ready CSV.
- `screenshots/`: evidence generated from the actual commands and outputs.

