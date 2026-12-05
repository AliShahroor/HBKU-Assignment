#!/bin/bash
# ABLATIONS (extra, not required by the lab). Main recipe (Qwen3-1.7B, group 4, 8 cases per step, 200 steps, seed 660)
# with ONE thing changed per run. Each run = 200-step GRPO training + the format-free analysis.
#   abl_lr1e5   : learning rate 1e-5 (2x the main run)
#   abl_lr2e6   : learning rate 2e-6 (0.4x)
#   abl_noscale : advantages are NOT divided by the group std (reward - group mean only)
#   abl_kl004   : KL penalty beta = 0.04 against the base model
# Usage: bash scripts/19_ablation_runs.sh    (GPUs 1, 2, 3; edit below to change)
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p logs results/extra extra_adapters
run_one() {
  local gpu=$1 tag=$2; shift 2
  mkdir -p results/extra/$tag
  for attempt in 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/03_train_grpo.py --tag $tag "$@" > logs/extra_${tag}_train.log 2>&1 && break
    grep -q "CUDA driver initialization failed" logs/extra_${tag}_train.log || { echo "$tag TRAIN FAILED"; return 1; }
    sleep 20
  done
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/12_format_free_analysis.py --adapter extra_adapters/$tag --out results/extra/$tag/analysis.json > logs/extra_${tag}_analysis.log 2>&1 && echo "$tag DONE" || echo "$tag ANALYSIS FAILED"
}
( run_one 1 abl_lr1e5 --lr 1e-5; run_one 1 abl_kl004 --beta 0.04 ) &
sleep 90
( run_one 2 abl_lr2e6 --lr 2e-6 ) &
sleep 90
( run_one 3 abl_noscale --scale-rewards none ) &
wait
echo ABLATIONS_ALL_DONE
