#!/bin/bash -l
# EXTRA (not required by the lab). The same GRPO recipe on a larger Qwen3 model, on one H200.
# NOT TESTED on Panther (written from the conventions of the WattBot H200 job); the pipeline itself was tested locally,
# including fully offline loading from the Hugging Face cache.
#
# Run from the project folder (job logs go to ./logs):
#   cd <path to the DSEG660_GRPO project folder>
#   # 1) quick test, a few minutes (3 GRPO steps, writes only to a scratch folder):
#   sbatch --time=00:30:00 --export=ALL,SMOKE=1,COD_MODEL=Qwen/Qwen3-8B,COD_REVISION=b968826d9c46dd6066d109eabc6255188de91218,TAG=smoke_q8b panther/run_grpo_large.sbatch
#   # 2) the real runs, one model per job:
#   sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-8B,COD_REVISION=b968826d9c46dd6066d109eabc6255188de91218,TAG=q8b_g4_s660 panther/run_grpo_large.sbatch
#   sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-14B,COD_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18,TAG=q14b_g4_s660 panther/run_grpo_large.sbatch
# Results: results/extra/$TAG (training log, case order, analysis.json) and extra_adapters/$TAG.
# The models must already be in the Hugging Face cache (this job runs offline); they were downloaded from the login machine.
#SBATCH -J grpo-cod
#SBATCH -o logs/panther-%x-%j.out
#SBATCH -e logs/panther-%x-%j.err
#SBATCH -p gpu-H200
#SBATCH -q h200_qos
#SBATCH --gres=gpu:H200_141GB:1
#SBATCH -A H200
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=03:00:00

set -euo pipefail
module load cuda12.2/toolkit/12.2.1 slurm

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"      # submit from the project folder (it must contain a logs/ folder)
PY="${ROOT}/.venv/bin/python"                    # same environment as on the local machine (PyTorch 2.11 + CUDA 12.8 wheels)
: "${COD_MODEL:?set COD_MODEL}"; : "${COD_REVISION:?set COD_REVISION}"; : "${TAG:?set TAG}"
export COD_MODEL COD_REVISION COD_SEED="${COD_SEED:-660}"

cd "${ROOT}"
RUNTIME="${ROOT}/.runtime/grpo-${SLURM_JOB_ID:-local}"
mkdir -p logs results/extra "${RUNTIME}/triton" "${RUNTIME}/torchinductor"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="${RUNTIME}/triton" TORCHINDUCTOR_CACHE_DIR="${RUNTIME}/torchinductor"
export TMPDIR="${RUNTIME}" TMP="${RUNTIME}" TEMP="${RUNTIME}"
export OMP_NUM_THREADS=1

echo "job ${SLURM_JOB_ID:-local} on $(hostname): model ${COD_MODEL} @ ${COD_REVISION:0:8}, tag ${TAG}, seed ${COD_SEED}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"${PY}" - <<'EOF'
import sys, torch
ok = torch.cuda.is_available()
print("torch", torch.__version__, "| cuda available:", ok, "|", torch.cuda.get_device_name(0) if ok else "no GPU")
if not ok:
    sys.exit("CUDA is not available to this PyTorch build on this node. Stopping instead of failing later. "
             "Check the driver with nvidia-smi; if it is older than CUDA 12.8, install matching wheels "
             "(pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126) and point PY at that environment.")
EOF

if [ "${SMOKE:-0}" = "1" ]; then
  echo "SMOKE test: 3 GRPO steps, scratch output only"
  "${PY}" scripts/03_train_grpo.py --smoke --steps 3 --scratch "${RUNTIME}/smoke_${TAG}"
  echo "smoke test passed"
  exit 0
fi

"${PY}" scripts/03_train_grpo.py --tag "${TAG}"
"${PY}" scripts/12_format_free_analysis.py --adapter "extra_adapters/${TAG}" --out "results/extra/${TAG}/analysis.json"
echo "done: ${TAG}"
