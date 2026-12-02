"""Rollout calibration: two independent groups of 4 per case vs one group of 8 per case.

Same 128 calibration cases (from the training pool), same pretrained 4-bit model, same prompt, same
temperature/top-p/top-k, 3-token completion cap; 1,024 sampled answers per setting. Sampling time is
measured after a warm-up. A group is "mixed" when it has at least one reward 1 and at least one reward 0
(an invalid reply is reward 0).

DECISION RULE (fixed before any calibration run): choose the group size with the higher number of mixed
groups per minute of sampling in the headline run (seed 660). The extra replicates (other seeds, alternating
order) are a check on noise: if their mean disagrees with the headline run, the replicate mean decides.

Usage: python scripts/02_calibrate.py [--replicates 5]
"""
import unsloth  # noqa: F401  (must be imported before transformers/trl)
import argparse, json, platform, statistics, sys, time
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C

SETTINGS = {"4x2": dict(k=4, passes=2, label="two independent groups of 4 per case"),
            "8x1": dict(k=8, passes=1, label="one group of 8 per case")}


def run_setting(model, tok, prompts, name, seed):
    s = SETTINGS[name]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    passes = []
    for p in range(s["passes"]):
        # seed once at the start of the setting; later passes continue the random stream (independent draws)
        passes.append(C.sample_completions(model, tok, prompts, s["k"], seed=seed if p == 0 else None))
    torch.cuda.synchronize()
    return passes, time.perf_counter() - t0


def score(passes, refs):
    groups = []                                   # one entry per (case, pass)
    for p, comp in enumerate(passes):
        for i, group in enumerate(comp):
            parsed = [C.parse_choice(t) for t in group]
            rewards = [1.0 if (st == "ok" and ch == refs[i]) else 0.0 for ch, st in parsed]
            groups.append({"case": i, "pass": p, "completions": group, "status": [st for _, st in parsed],
                           "rewards": rewards})
    return groups


def metrics(groups, seconds):
    n_ans = sum(len(g["rewards"]) for g in groups)
    stat = [s for g in groups for s in g["status"]]
    mixed = [g for g in groups if 1.0 in g["rewards"] and 0.0 in g["rewards"]]
    return {
        "answers": n_ans, "groups": len(groups),
        "scorable": stat.count("ok"), "scorable_rate": stat.count("ok") / n_ans,
        "malformed": stat.count("malformed"), "ambiguous": stat.count("ambiguous"),
        "mean_reward": sum(sum(g["rewards"]) for g in groups) / n_ans,
        "mixed_groups": len(mixed), "mixed_pct": len(mixed) / len(groups),
        "all_correct_groups": sum(1 for g in groups if all(r == 1.0 for r in g["rewards"])),
        "all_zero_groups": sum(1 for g in groups if all(r == 0.0 for r in g["rewards"])),
        "cases_with_a_mixed_group": len({g["case"] for g in mixed}),
        "sampling_seconds": seconds, "mixed_per_minute": len(mixed) / (seconds / 60.0),
        "answers_per_second": n_ans / seconds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--case-batch", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "results" / "calibration.json"))
    args = ap.parse_args()

    _, calibration, _ = C.load_splits()
    assert len(calibration) == 128
    model, tok = C.load_model()
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)
    prompts = [C.render_prompt(tok, c) for c in calibration]
    refs = [c["answer"] for c in calibration]

    # warm-up (not timed): both group sizes, twice, so kernels and caches are initialised
    for _ in range(2):
        for name in SETTINGS:
            C.sample_completions(model, tok, prompts[:args.case_batch], SETTINGS[name]["k"], seed=0,
                                 batch_size=args.case_batch)
    torch.cuda.synchronize()

    reps = []
    for r in range(args.replicates):
        seed = C.SEED + r
        order = ["4x2", "8x1"] if r % 2 == 0 else ["8x1", "4x2"]     # alternate order to cancel drift
        rec = {"replicate": r, "seed": seed, "order": order, "settings": {}}
        for name in order:
            passes, secs = run_setting(model, tok, prompts, name, seed)
            groups = score(passes, refs)
            rec["settings"][name] = metrics(groups, secs)
            if r == 0:   # keep the raw samples of the headline run as evidence
                with open(ROOT / "results" / f"calibration_samples_{name}_seed{seed}.jsonl", "w") as f:
                    for g in groups:
                        f.write(json.dumps({"case_id": calibration[g["case"]]["case_id"], "reference": refs[g["case"]],
                                            "pass": g["pass"], "completions": g["completions"],
                                            "status": g["status"], "rewards": g["rewards"]}) + "\n")
        reps.append(rec)
        print(f"replicate {r} seed {seed} order {order}: " + " | ".join(
            f"{n}: scorable {m['scorable_rate']:.3f} mixed {m['mixed_groups']}/{m['groups']} "
            f"({100*m['mixed_pct']:.1f}%) {m['sampling_seconds']:.2f}s {m['mixed_per_minute']:.0f}/min"
            for n, m in rec["settings"].items()), flush=True)

    def mean_sd(name, key):
        v = [x["settings"][name][key] for x in reps]
        return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

    head = reps[0]["settings"]
    choice_headline = max(head, key=lambda n: head[n]["mixed_per_minute"])
    mean_mpm = {n: mean_sd(n, "mixed_per_minute")[0] for n in SETTINGS}
    choice_mean = max(mean_mpm, key=mean_mpm.get)
    chosen = choice_headline if choice_headline == choice_mean else choice_mean
    summary = {n: {k: dict(zip(("mean", "sd"), mean_sd(n, k))) for k in
                   ("scorable_rate", "mixed_groups", "mixed_pct", "sampling_seconds", "mixed_per_minute", "mean_reward")}
               for n in SETTINGS}
    out = {
        "settings_description": {n: s["label"] for n, s in SETTINGS.items()},
        "fixed": {"cases": len(calibration), "answers_per_setting": 1024, "max_new_tokens": C.MAX_NEW_TOKENS,
                  "temperature": C.TEMPERATURE, "top_p": C.TOP_P, "top_k": C.TOP_K,
                  "case_batch_size": args.case_batch, "timing": "tokenise + generate + decode, after 2 warm-up rounds, "
                  "torch.cuda.synchronize() before and after", "model": C.MODEL, "revision": C.REVISION,
                  "quantisation": "bitsandbytes NF4 4-bit", "dtype": str(model.dtype)},
        "decision_rule": "higher mixed groups per sampling minute in the headline run (seed 660); "
                         "if the replicate mean disagrees, the replicate mean decides",
        "headline_seed": reps[0]["seed"], "headline": head, "replicates": reps, "replicate_summary": summary,
        "choice_by_headline": choice_headline, "choice_by_replicate_mean": choice_mean,
        "chosen_setting": chosen, "chosen_group_size": SETTINGS[chosen]["k"],
        "environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                        "transformers": transformers.__version__, "python": platform.python_version()},
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print("headline choice:", choice_headline, "| replicate-mean choice:", choice_mean, "| CHOSEN:", chosen,
          f"(group size {SETTINGS[chosen]['k']})")


if __name__ == "__main__":
    main()
