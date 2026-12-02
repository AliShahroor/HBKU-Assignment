#!/bin/bash
# EXTRA experiments (not required by the lab). Each run = one 200-step GRPO training + the format-free analysis.
# Same recipe as the main run (learning rate 5e-6, 200 steps, 32 completions per step, 3-token cap) except where noted:
#   g4_s661, g4_s662        : main recipe (group size 4, 8 cases per step), other seeds
#   g8_s660, g8_s661, g8_s662: group size 8, 4 cases per step (same 32 completions per step), seeds 660-662
#   q06b_g4_s660, q4b_g4_s660: Qwen3-0.6B and Qwen3-4B, main recipe, seed 660
# Usage: bash scripts/14_extra_runs.sh        (uses GPUs 1, 2, 3 in parallel; edit LANE_GPUS to change)
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
M06="Qwen/Qwen3-0.6B";  R06="c1899de289a04d12100db370d81485cdf75e47ca"
M4="Qwen/Qwen3-4B";     R4="1cfa9a7208912126459214e8b04321603b3df60c"
M17="Qwen/Qwen3-1.7B";  R17="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
mkdir -p logs results/extra extra_adapters

# run_one <gpu> <tag> <model> <revision> <seed> <extra training args...>
run_one() {
  local gpu=$1 tag=$2 model=$3 rev=$4 seed=$5; shift 5
  mkdir -p results/extra/$tag
  for attempt in 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu COD_MODEL=$model COD_REVISION=$rev COD_SEED=$seed $PY scripts/03_train_grpo.py --tag $tag "$@" > logs/extra_${tag}_train.log 2>&1 && break
    grep -q "CUDA driver initialization failed" logs/extra_${tag}_train.log || { echo "$tag TRAIN FAILED"; return 1; }
    sleep 20
  done
  for attempt in 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu COD_MODEL=$model COD_REVISION=$rev COD_SEED=$seed $PY scripts/12_format_free_analysis.py --adapter extra_adapters/$tag --out results/extra/$tag/analysis.json > logs/extra_${tag}_analysis.log 2>&1 && { echo "$tag DONE"; return 0; }
    grep -q "CUDA driver initialization failed" logs/extra_${tag}_analysis.log || { echo "$tag ANALYSIS FAILED"; return 1; }
    sleep 20
  done
}

( run_one 1 q4b_g4_s660  $M4  $R4  660;  run_one 1 q06b_g4_s660 $M06 $R06 660 ) &
sleep 90
( run_one 2 g4_s661 $M17 $R17 661; run_one 2 g8_s660 $M17 $R17 660 --group-size 8 --prompts-per-step 4; run_one 2 g8_s662 $M17 $R17 662 --group-size 8 --prompts-per-step 4 ) &
sleep 90
( run_one 3 g4_s662 $M17 $R17 662; run_one 3 g8_s661 $M17 $R17 661 --group-size 8 --prompts-per-step 4 ) &
wait
echo EXTRA_ALL_DONE
