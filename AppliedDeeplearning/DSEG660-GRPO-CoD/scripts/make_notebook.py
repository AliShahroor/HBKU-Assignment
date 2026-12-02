"""Build notebooks/DSEG660_GRPO_CoD.ipynb: a runnable walk-through of the whole experiment.

By default the notebook only loads and displays the saved results (fast, no GPU). Set the RUN_* flags to True
to recompute a step on the GPU.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# GRPO Lab: reward design with Chain of Diagnosis (CoD)

Qwen3-1.7B, Unsloth, 4-bit LoRA, GRPO with a binary verifier reward on synthetic CoD cases.

**Setup:** `pip install -r requirements.txt` (Python 3.12, PyTorch 2.11 + CUDA 12.8, one 16 GB GPU).
By default this notebook only displays the saved results. Set a flag below to `True` to recompute that step.
""")
code("""
import json, os, subprocess, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)
PY = str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv").exists() else sys.executable
RUN_VERIFIER_TESTS, RUN_CALIBRATION, RUN_TRAINING, RUN_EVALUATION = False, False, False, False   # GPU steps
def sh(cmd):
    print("$", cmd); subprocess.run(cmd, shell=True, check=True)
R = ROOT / "results"
""")

md("## 1. Reward verifier (20 points)\nOne unambiguous choice A, B or C earns 1 if it equals the reference letter; everything else earns 0.")
code("""
if RUN_VERIFIER_TESTS:
    sh(f"{PY} -m pytest -q -p no:cacheprovider tests && {PY} scripts/01_verifier_evidence.py")
rows = pd.DataFrame(json.load(open(R / "verifier_tests.json")))
display(rows.groupby("category").agg(replies=("pass", "size"), passed=("pass", "sum"), reward_1=("reward", "sum")).loc[["correct", "incorrect", "malformed", "ambiguous"]])
rows[["category", "reference", "completion", "parsed_choice", "status", "reward", "pass"]].head(60)
""")

md("## 2. Rollout calibration (25 points)\nSame 128 cases, same pretrained 4-bit model, 3-token cap, 1,024 answers per setting.")
code("""
if RUN_CALIBRATION:
    sh(f"{PY} scripts/02_calibrate.py")
cal = json.load(open(R / "calibration.json"))
head = pd.DataFrame(cal["headline"]).T
head = head[["answers", "groups", "scorable", "scorable_rate", "mixed_groups", "mixed_pct", "sampling_seconds", "mixed_per_minute"]]
head.index = [cal["settings_description"][i] for i in head.index]
display(head.round(3))
print("decision rule:", cal["decision_rule"])
print("chosen group size:", cal["chosen_group_size"])
pd.DataFrame(cal["replicate_summary"]).T.map(lambda d: f"{d['mean']:.2f} +/- {d['sd']:.2f}")
""")
code("""Image(str(ROOT / "report" / "figures" / "calibration.png"))""")

md("## 3. GRPO training (20 points)")
code("""
if RUN_TRAINING:
    sh(f"{PY} scripts/03_train_grpo.py")
meta = json.load(open(R / "train_meta.json"))
keys = ["model", "revision", "seed", "quantisation", "group_size", "completions_per_step", "steps", "max_completion_tokens",
        "temperature", "top_p", "learning_rate", "lr_scheduler", "optimizer", "loss_type", "beta_kl",
        "training_wall_time_seconds_including_rollouts", "peak_allocated_gpu_memory_GB"]
display(pd.Series({k: meta[k] for k in keys}).to_frame("value"))
display(pd.Series(meta["hardware"]).to_frame("hardware")); display(pd.Series(meta["versions"]).to_frame("versions"))
order = json.load(open(R / "train_case_order.json"))
print(order["method"]); print({k: v for k, v in order.items() if k not in ("order", "method")})
""")
code("""Image(str(ROOT / "report" / "figures" / "training.png"))""")

md("## 4. Held-out evaluation (20 points)\nSame 240 cases, same prompt, greedy decoding, 3-token cap, same verifier for the base model and the adapter.")
code("""
if RUN_EVALUATION:
    sh(f"{PY} scripts/04_evaluate.py")
ev = json.load(open(R / "heldout_summary.json"))
display(pd.DataFrame({"base": {"scorable (of 240)": ev["base"]["scorable"], "correct (of 240)": ev["base"]["correct"]},
                      "adapter": {"scorable (of 240)": ev["adapter"]["scorable"], "correct (of 240)": ev["adapter"]["correct"]}}))
print({k: ev[k] for k in ("incorrect_to_correct", "correct_to_incorrect", "correct_both", "incorrect_both", "mcnemar_exact_p")})
print("batch-size-1 check:", ev.get("batch_size_1_check"))
""")
code("""Image(str(ROOT / "report" / "figures" / "heldout.png"))""")
code("""
flips = json.load(open(R / "heldout_flipped_cases.json"))
case = flips[0]
print(case["case_id"], case["direction"], "| reference:", case["reference"], "(" + case["target"] + ")")
print("findings:", "; ".join(case["findings"])); print("options:", case["options"])
print("base greedy:", repr(case["base_greedy"]), "| adapter greedy:", repr(case["adapter_greedy"]))
print("base sampled x8 rewards:   ", case["base_sampled8_rewards"])
print("adapter sampled x8 rewards:", case["adapter_sampled8_rewards"])
""")

md("## Extra experiments (Appendix B, not required by the lab)\nFormat-free comparison, three seeds per group size, and three model sizes. Evidence in `results/extra/`.")
code("""
ext = json.load(open(R / "extra" / "summary.json"))
pd.DataFrame({k: {"model": v["model"], "group size": v["group_size"], "seed": v["seed"],
                  "base scorable/correct": f"{v['lab_protocol']['base_scorable']}/{v['lab_protocol']['base_correct']}",
                  "adapter scorable/correct": f"{v['lab_protocol']['adapter_scorable']}/{v['lab_protocol']['adapter_correct']}",
                  "improved/regressed": f"{v['lab_protocol']['improved']}/{v['lab_protocol']['regressed']}",
                  "forced choice after prefix, base -> adapter (of 720)": f"{v['forced_choice_all_rotations_of_720']['natural']['base']} -> {v['forced_choice_all_rotations_of_720']['natural']['adapter']}",
                  "mixed groups, steps 1-20 -> 101-200": f"{v['mixed_share_steps_1_20']:.2f} -> {v['mixed_share_steps_101_200']:.2f}"}
              for k, v in ext.items()}).T
""")
code("""Image(str(ROOT / "report" / "figures" / "extra.png"))""")

md("## 5. Interpretation (15 points)\nSee `REPORT.md` / `REPORT.pdf` for the written interpretation.\n\nTo reproduce everything: `bash run_all.sh`.")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "DSEG660_GRPO_CoD.ipynb"
out.parent.mkdir(exist_ok=True)
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
