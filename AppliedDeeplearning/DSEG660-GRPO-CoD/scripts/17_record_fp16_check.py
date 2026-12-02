"""Record the float16 (T4-style) pipeline check: a 6-step GRPO run and a held-out evaluation with COD_DTYPE=float16.
Usage: python scripts/17_record_fp16_check.py <dir with train_meta.json and eval/heldout_summary.json>"""
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); ROOT = Path(__file__).resolve().parents[1]
m = json.load(open(d / "train_meta.json")); e = json.load(open(d / "eval" / "heldout_summary.json"))
out = {"purpose": "pipeline check of the float16 path used on a GPU without bf16 (for example a T4); not a result",
       "how": "COD_DTYPE=float16 python scripts/03_train_grpo.py --smoke --steps 6, then COD_DTYPE=float16 python scripts/04_evaluate.py --skip-extras",
       "training": {"precision": m["quantisation"], "steps": m["steps"], "peak_allocated_GB": m["peak_allocated_gpu_memory_GB"],
                    "mean_reward_per_step": [round(h["reward"], 3) for h in m["log_history"] if "reward" in h]},
       "heldout_base": {"scorable": e["base"]["scorable"], "correct": e["base"]["correct"]},
       "heldout_6step_adapter": {"scorable": e["adapter"]["scorable"], "correct": e["adapter"]["correct"],
                                 "improved": e["incorrect_to_correct"], "regressed": e["correct_to_incorrect"]}}
json.dump(out, open(ROOT / "results" / "fp16_check.json", "w"), indent=1)
print(json.dumps(out))
