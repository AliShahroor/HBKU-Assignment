# GRPO Lab: reward design with Chain of Diagnosis (CoD)

Ali Shahroor | DSEG660 Applied Deep Learning | Hamad Bin Khalifa University

Qwen3-1.7B (revision `70d244cc`), Unsloth, 4-bit LoRA, GRPO with a binary verifier reward on 480 synthetic CoD training cases.
The full write-up is `REPORT.pdf` (also `REPORT.md`).

## Results at a glance

| | Value |
|---|---|
| Group size chosen by calibration | **4** (63.5 vs 60.6 mixed groups per sampling minute for 2 x 4 vs 1 x 8) |
| GRPO run | 200 steps, 764 s including rollouts, peak 4.60 GB allocated, seed 660 |
| Held-out base model | 167 scorable, 99 correct of 240 |
| Held-out GRPO adapter | 240 scorable, 132 correct of 240 |
| Incorrect to correct / correct to incorrect | 35 / 2 |

Most of the gain is the answer format: 30 of the 35 improvements are cases where the base reply was unscorable. See the report, section 5 and 6.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # PyTorch 2.11 + CUDA 12.8 wheels, Unsloth, TRL, PEFT, bitsandbytes
```

One GPU with 16 GB is enough (peak 4.6 GB). The code uses bf16 when the GPU supports it and float16 otherwise (for example on a T4).

## Run

```bash
CUDA_VISIBLE_DEVICES=0 bash run_all.sh   # about 30 minutes on an NVIDIA A16
```

`run_all.sh` overwrites `results/` and `adapter/`, so run it in a copy of this folder. A clean-room run from this ZIP reproduced every number exactly (the adapter weights have the same SHA-256; `results/clean_room_rerun.json`). To force the float16 path used on a T4, set `COD_DTYPE=float16`.

or step by step: `pytest tests`, `python scripts/02_calibrate.py`, `python scripts/03_train_grpo.py`, `python scripts/04_evaluate.py`, then `05_make_figures.py` and `06_make_report.py`.
`notebooks/DSEG660_GRPO_CoD.ipynb` shows every result and can re-run each GPU step (set the `RUN_*` flags).

## Get the adapter weights

This repository holds the code, data, results and the adapter configuration. The trained adapter (`adapter_model.safetensors`, 70 MB) and the full submission ZIP are attached to the release
[`dseg660-grpo-v1.0`](https://github.com/AliShahroor/HBKU-Assignment/releases/tag/dseg660-grpo-v1.0). Unzip `dseg660-grpo-adapter.zip` into `adapter/` (next to `adapter_config.json`) before using the adapter.

## Use the saved adapter

```python
import sys; sys.path.insert(0, "scripts")
import cod_common as C
model, tok = C.load_model(adapter="adapter")      # 4-bit Qwen3-1.7B at the pinned revision + the LoRA adapter
prompt = C.render_prompt(tok, case)               # case = one record of data/held-out.jsonl
print(C.greedy_completions(model, tok, [prompt])[0])
```

## Extra experiments (not required by the lab)

Report, Appendix B: a format-free test of base vs adapter, three seeds per group size (4 and 8), and Qwen3-0.6B and 4B. Scripts `12` to `15`, evidence in `results/extra/`.

```bash
bash scripts/14_extra_runs.sh        # about 70 minutes on three 16 GB GPUs (the extra adapters are written to extra_adapters/)
python scripts/15_aggregate_extras.py
```

Larger models on Panther (prepared, not run): from the project folder

```bash
sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-8B,COD_REVISION=b968826d9c46dd6066d109eabc6255188de91218,TAG=q8b_g4_s660 panther/run_grpo_large.sbatch
sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-14B,COD_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18,TAG=q14b_g4_s660 panther/run_grpo_large.sbatch
```

## Files

```
data/         course data (train, held-out, calibration IDs) with checksums in results/data_sha256.txt
scripts/      cod_common.py (prompt, verifier, loading), 02 calibration, 03 training, 04 evaluation, 05-06 figures and report, 07-11 diagnostics, 12-15 extra experiments, 16-17 reproduction checks
panther/      SLURM script for Qwen3-8B / 14B (prepared, not run)
tests/        verifier tests and the table of test replies
adapter/      saved LoRA adapter and its configuration
results/      every measurement: calibration, training log and case order, held-out replies, verifier evidence, diagnostics
report/       figures and the pip freeze of the environment
logs/         console logs of the runs
REPORT.pdf    short report (REPORT.md is the same text)
```

Numbers can differ slightly with the batch size and the LoRA code path (report, Appendix A): the adapter always scores 131-132 correct of 240.
