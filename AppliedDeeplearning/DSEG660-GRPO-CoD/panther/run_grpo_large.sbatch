#!/bin/bash -l
# EXTRA (not required by the lab), NOT RUN and NOT TESTED on Panther: the same GRPO recipe on a larger Qwen3 model.
# Submit from the project folder (job logs go to ./logs), one model per job:
#   sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-8B,COD_REVISION=b968826d9c46dd6066d109eabc6255188de91218,TAG=q8b_g4_s660 panther/run_grpo_large.sbatch
#   sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-14B,COD_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18,TAG=q14b_g4_s660 panther/run_grpo_large.sbatch
# Results land in results/extra/$TAG (training log, case order, analysis.json); the adapter in extra_adapters/$TAG.
#SBATCH -J grpo-cod
#SBATCH -o logs/panther-%x-%j.out
#SBATCH -e logs/panther-%x-%j.err
#SBATCH -p gpu-H200
#SBATCH -q h200_qos
#SBATCH --gres=gpu:H200_141GB:1
#SBATCH -A H200
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=03:00:00

set -euo pipefail
module load cuda12.2/toolkit/12.2.1 slurm

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"      # submit from the project folder (it must contain a logs/ folder)
PY="${ROOT}/.venv/bin/python"          # same environment as on the local machine (PyTorch 2.11 + CUDA 12.8 wheels)
: "${COD_MODEL:?set COD_MODEL}"; : "${COD_REVISION:?set COD_REVISION}"; : "${TAG:?set TAG}"
export COD_MODEL COD_REVISION COD_SEED="${COD_SEED:-660}"

cd "${ROOT}"
mkdir -p logs results/extra
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

# Check the GPU is usable with these wheels. If this prints False, the node driver is older than CUDA 12.8:
# create a venv with matching wheels (e.g. pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126)
# plus requirements.txt, and point PY at it.
"${PY}" -c "import torch; print('cuda available:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

"${PY}" scripts/03_train_grpo.py --tag "${TAG}"
"${PY}" scripts/12_format_free_analysis.py --adapter "extra_adapters/${TAG}" --out "results/extra/${TAG}/analysis.json"
echo "done: ${TAG}"
