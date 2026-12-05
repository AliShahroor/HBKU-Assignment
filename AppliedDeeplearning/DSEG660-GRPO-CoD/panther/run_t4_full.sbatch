#!/bin/bash -l
# EXTRA. The whole lab (calibrate -> GRPO train -> held-out evaluation) on Qwen3-1.7B on a T4, as the assignment describes.
# A T4 has no bf16, so everything runs in float16 (COD_DTYPE=float16). The run happens in a COPY of the project
# (./t4_run) so the verified results/ and adapter/ in this folder are never overwritten.
#
# 1) find the T4 node type (run on the login node):
#      scontrol show node | grep -E "NodeName=|^ +Gres=" | paste - - | grep -i t4   (Panther: crimv3srv027, gpu:T4_16GB)
#    the Gres name is T4_16GB
# 2) submit from the project folder (set PART/ACCT/QOS only if your account needs them):
#      cd <path to the DSEG660_GRPO project folder>
#      sbatch --gres=gpu:T4_16GB:1 -p gpu-all panther/run_t4_full.sbatch
#SBATCH -J grpo-t4
#SBATCH -o logs/panther-%x-%j.out
#SBATCH -e logs/panther-%x-%j.err
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=06:00:00

set -euo pipefail
SRC="${SLURM_SUBMIT_DIR:-$PWD}"
RUN="${SRC}/t4_run"
mkdir -p "${RUN}"
rsync -a --exclude t4_run --exclude '*.zip' --exclude extra_adapters --exclude unsloth_compiled_cache \
      --exclude results --exclude adapter --exclude logs --exclude .runtime "${SRC}/" "${RUN}/"
ln -sfn "${SRC}/.venv" "${RUN}/.venv" 2>/dev/null || true
cd "${RUN}"
mkdir -p logs results report/figures .runtime
export COD_DTYPE=float16 HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR="${RUN}/.runtime/triton" TORCHINDUCTOR_CACHE_DIR="${RUN}/.runtime/inductor" TMPDIR="${RUN}/.runtime"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
PY=.venv/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$PY - <<'PYEOF'
import torch
print("GPU:", torch.cuda.get_device_name(0), "| bf16 supported:", torch.cuda.is_bf16_supported())
PYEOF
$PY -m pytest -q -p no:cacheprovider tests
$PY scripts/02_calibrate.py 2>&1 | tee logs/calibrate.log
$PY scripts/03_train_grpo.py 2>&1 | tee logs/train_grpo.log
$PY scripts/04_evaluate.py 2>&1 | tee logs/evaluate.log
$PY scripts/05_make_figures.py
echo "done: results in ${RUN}/results"
