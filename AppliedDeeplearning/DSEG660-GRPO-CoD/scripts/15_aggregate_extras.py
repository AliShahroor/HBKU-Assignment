"""EXTRA: collect the extra runs into results/extra/summary.json (one record per run)."""
import json, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
RUNS = [  # tag, label, model, group size, seed
    ("main", "1.7B, group 4, seed 660 (main run)", "Qwen3-1.7B", 4, 660),
    ("g4_s661", "1.7B, group 4, seed 661", "Qwen3-1.7B", 4, 661),
    ("g4_s662", "1.7B, group 4, seed 662", "Qwen3-1.7B", 4, 662),
    ("g8_s660", "1.7B, group 8, seed 660", "Qwen3-1.7B", 8, 660),
    ("g8_s661", "1.7B, group 8, seed 661", "Qwen3-1.7B", 8, 661),
    ("g8_s662", "1.7B, group 8, seed 662", "Qwen3-1.7B", 8, 662),
    ("q06b_g4_s660", "0.6B, group 4, seed 660", "Qwen3-0.6B", 4, 660),
    ("q4b_g4_s660", "4B, group 4, seed 660", "Qwen3-4B", 4, 660),
    ("q8b_g4_s660", "8B, group 4, seed 660 (Panther)", "Qwen3-8B", 4, 660),     # optional: only if the Panther job was run
    ("q14b_g4_s660", "14B, group 4, seed 660 (Panther)", "Qwen3-14B", 4, 660),  # optional
    ("abl_lr1e5", "ablation: learning rate 1e-5", "Qwen3-1.7B", 4, 660),
    ("abl_lr2e6", "ablation: learning rate 2e-6", "Qwen3-1.7B", 4, 660),
    ("abl_noscale", "ablation: no group-std scaling", "Qwen3-1.7B", 4, 660),
    ("abl_kl004", "ablation: KL penalty beta 0.04", "Qwen3-1.7B", 4, 660),
]
summary = {}
for tag, label, model, G, seed in RUNS:
    d = (R if tag == "main" else R / "extra" / tag)
    an = json.load(open(R / "extra" / ("format_free_main_adapter.json" if tag == "main" else f"{tag}/analysis.json"))) if (
        (R / "extra" / ("format_free_main_adapter.json" if tag == "main" else f"{tag}/analysis.json")).exists()) else None
    if an is None or not (d / "train_meta.json").exists():
        print("missing:", tag); continue
    meta = json.load(open(d / "train_meta.json"))
    steps = [json.loads(l) for l in open(d / "grpo_train_steps.jsonl")]
    share = lambda xs: st.mean(s["mixed_groups"] / s["groups"] for s in xs)
    g = an["greedy_3token_protocol"]; fc = an["forced_choice"]
    summary[tag] = {
        "label": label, "model": model, "group_size": G, "seed": seed, "prompts_per_step": meta["prompts_per_step"],
        "train_seconds": meta["training_wall_time_seconds_including_rollouts"], "peak_gpu_GB": meta["peak_allocated_gpu_memory_GB"],
        "mixed_share_steps_1_20": share(steps[:20]), "mixed_share_steps_101_200": share(steps[100:]),
        "scorable_steps_1_20": st.mean(s["scorable_rate"] for s in steps[:20]), "scorable_steps_101_200": st.mean(s["scorable_rate"] for s in steps[100:]),
        "mean_reward_steps_101_200": st.mean(s["mean_reward"] for s in steps[100:]),
        "lab_protocol": {"base_scorable": g["base"]["scorable"], "base_correct": g["base"]["correct"], "adapter_scorable": g["adapter"]["scorable"],
                         "adapter_correct": g["adapter"]["correct"], "improved": g["incorrect_to_correct"], "regressed": g["correct_to_incorrect"]},
        "forced_choice_all_rotations_of_720": {v: {w: fc[v][w]["all_rotations_correct"] for w in ("base", "adapter")} for v in ("bare", "natural")},
        "same_diagnosis_in_3_rotations": {v: {w: fc[v][w]["same_diagnosis_in_all_3_rotations"] for w in ("base", "adapter")} for v in ("bare", "natural")},
        "position_share_bare_adapter": fc["bare"]["adapter"]["predicted_position_share_A_B_C"],
    }
json.dump(summary, open(R / "extra" / "summary.json", "w"), indent=1)
print(f"{len(summary)} runs aggregated")
for tag, v in summary.items():
    lp = v["lab_protocol"]; fb = v["forced_choice_all_rotations_of_720"]
    print(f"{tag:14s} base {lp['base_scorable']}/{lp['base_correct']} adapter {lp['adapter_scorable']}/{lp['adapter_correct']} flips {lp['improved']}/{lp['regressed']} | forced(720) bare {fb['bare']['base']}->{fb['bare']['adapter']} option {fb['natural']['base']}->{fb['natural']['adapter']} | mixed {v['mixed_share_steps_1_20']:.2f}->{v['mixed_share_steps_101_200']:.2f} | {v['train_seconds']:.0f}s {v['peak_gpu_GB']:.2f}GB")
