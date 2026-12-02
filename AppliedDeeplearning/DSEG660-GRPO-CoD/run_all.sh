#!/bin/bash
# Reproduce every number in the report on one GPU (about 30 minutes on an NVIDIA A16 16 GB).
# Usage: CUDA_VISIBLE_DEVICES=0 bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
mkdir -p logs results report/figures

$PY -m pytest -q -p no:cacheprovider tests            | tee results/verifier_pytest_output.txt   # verifier tests
$PY scripts/01_verifier_evidence.py                                                              # evidence table
$PY scripts/02_calibrate.py          2>&1 | tee logs/calibrate.log     # 4x2 vs 8x1 on the 128 calibration cases (~8 min)
$PY scripts/03_train_grpo.py         2>&1 | tee logs/train_grpo.log    # 200 GRPO steps (~15 min), writes ./adapter
$PY scripts/04_evaluate.py           2>&1 | tee logs/evaluate.log      # 240 held-out cases, base vs adapter (~8 min)
$PY scripts/05_make_figures.py                                                                   # figures
$PY scripts/06_make_report.py                                                                    # REPORT.md and REPORT.pdf
