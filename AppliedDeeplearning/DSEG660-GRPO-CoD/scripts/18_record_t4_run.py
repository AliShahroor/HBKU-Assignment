"""Record the full lab run on a Tesla T4 (float16): compare it with the shipped A16 (bf16) results.
Usage: python scripts/18_record_t4_run.py <copy of the project that ran on the T4>   (writes results/t4_run/ and results/t4_full_run.json)"""
import hashlib, json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]); dst = ROOT / "results" / "t4_run"; dst.mkdir(exist_ok=True)
for n in ("calibration.json", "train_meta.json", "grpo_train_steps.jsonl", "heldout_summary.json", "heldout_base.jsonl",
          "heldout_adapter.jsonl", "train_case_order.json"):
    shutil.copy(src / "results" / n, dst / n)
J = lambda base, n: json.load(open(base / "results" / n))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
out = {"purpose": "the whole lab (calibration, 200-step GRPO, held-out evaluation) run once on a Tesla T4 in float16, as the assignment describes; compared with the shipped NVIDIA A16 run (bf16)"}
for tag, base in (("a16_shipped", ROOT), ("t4_float16", src)):
    e, m, c = J(base, "heldout_summary.json"), J(base, "train_meta.json"), J(base, "calibration.json")
    out[tag] = {"gpu": m["hardware"]["gpu"], "precision": m["quantisation"], "chosen_group_size": c["chosen_group_size"],
                "base": [e["base"]["scorable"], e["base"]["correct"]], "adapter": [e["adapter"]["scorable"], e["adapter"]["correct"]],
                "improved": e["incorrect_to_correct"], "regressed": e["correct_to_incorrect"], "mcnemar_exact_p": e["mcnemar_exact_p"],
                "bootstrap95_difference": e["paired_bootstrap95_difference"], "training_seconds": m["training_wall_time_seconds_including_rollouts"],
                "peak_allocated_GB": m["peak_allocated_gpu_memory_GB"], "adapter_sha256": sha(base / ("adapter" if tag == "a16_shipped" else "adapter") / "adapter_model.safetensors")}
ra, rb = ([json.loads(l) for l in open(b / "results" / "heldout_adapter.jsonl")] for b in (ROOT, src))
out["adapter_same_letter_as_a16"] = sum(1 for x, y in zip(ra, rb) if x["parsed_choice"] == y["parsed_choice"]); out["cases"] = len(ra)
out["same_training_case_order"] = J(ROOT, "train_case_order.json")["order"] == J(src, "train_case_order.json")["order"]
json.dump(out, open(ROOT / "results" / "t4_full_run.json", "w"), indent=1); print(json.dumps(out, indent=1))
