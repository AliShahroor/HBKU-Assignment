"""Compare a clean-room re-run of run_all.sh (another copy of the project) with this project's shipped results.
Usage: python scripts/16_compare_rerun.py <path to the re-run copy> [--fp16 <dir with train_meta.json and eval/>]"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
other = Path(sys.argv[1])
J = lambda base, name: json.load(open(base / "results" / name))
L = lambda base, name: [json.loads(l) for l in open(base / "results" / name)]
out = {}
a, b = J(ROOT, "calibration.json"), J(other, "calibration.json")
out["chosen_group_size"] = {"shipped": a["chosen_group_size"], "rerun": b["chosen_group_size"]}
keys = ("answers", "groups", "scorable", "mixed_groups", "cases_with_a_mixed_group", "all_correct_groups", "all_zero_groups")
out["calibration_headline_counts_identical"] = all(a["headline"][s][k] == b["headline"][s][k] for s in ("4x2", "8x1") for k in keys)
out["calibration_sampling_seconds"] = {"shipped": {s: a["headline"][s]["sampling_seconds"] for s in ("4x2", "8x1")}, "rerun": {s: b["headline"][s]["sampling_seconds"] for s in ("4x2", "8x1")}}
ta, tb = J(ROOT, "train_meta.json"), J(other, "train_meta.json")
sa, sb = L(ROOT, "grpo_train_steps.jsonl"), L(other, "grpo_train_steps.jsonl")
out["training"] = {"steps": [len(sa), len(sb)], "case_order_identical": J(ROOT, "train_case_order.json")["order"] == J(other, "train_case_order.json")["order"],
                   "per_step_mean_reward_identical_steps": sum(1 for x, y in zip(sa, sb) if x["mean_reward"] == y["mean_reward"]),
                   "per_step_mixed_groups_identical_steps": sum(1 for x, y in zip(sa, sb) if x["mixed_groups"] == y["mixed_groups"]),
                   "wall_seconds": {"shipped": ta["training_wall_time_seconds_including_rollouts"], "rerun": tb["training_wall_time_seconds_including_rollouts"]},
                   "peak_allocated_GB": {"shipped": ta["peak_allocated_gpu_memory_GB"], "rerun": tb["peak_allocated_gpu_memory_GB"]}}
ea, eb = J(ROOT, "heldout_summary.json"), J(other, "heldout_summary.json")
ra, rb = L(ROOT, "heldout_adapter.jsonl"), L(other, "heldout_adapter.jsonl")
ba, bb = L(ROOT, "heldout_base.jsonl"), L(other, "heldout_base.jsonl")
out["heldout"] = {"base": [[ea["base"]["scorable"], ea["base"]["correct"]], [eb["base"]["scorable"], eb["base"]["correct"]]],
                  "adapter": [[ea["adapter"]["scorable"], ea["adapter"]["correct"]], [eb["adapter"]["scorable"], eb["adapter"]["correct"]]],
                  "improved_regressed": [[ea["incorrect_to_correct"], ea["correct_to_incorrect"]], [eb["incorrect_to_correct"], eb["correct_to_incorrect"]]],
                  "adapter_replies_identical": sum(1 for x, y in zip(ra, rb) if x["completion"] == y["completion"]),
                  "base_replies_identical": sum(1 for x, y in zip(ba, bb) if x["completion"] == y["completion"]), "cases": len(ra)}
json.dump(out, open(ROOT / "results" / "clean_room_rerun.json", "w"), indent=1)
print(json.dumps(out, indent=1))
