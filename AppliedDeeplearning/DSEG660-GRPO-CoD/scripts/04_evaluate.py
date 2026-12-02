"""Held-out evaluation: base model vs LoRA adapter on the 240 held-out cases.

Identical for both models: same 4-bit base weights in the same process (the base result is produced with the
adapter disabled), same prompts (Qwen non-thinking template), greedy decoding, 3-token cap, left padding, the same
verifier. An invalid reply earns reward 0 and counts as incorrect.

Also writes: flip counts, McNemar exact test, paired bootstrap CI, a batch-size-1 stability check, first-token
letter probabilities, and a post-training rollout check (4 x 2 groups) on the 128 calibration cases.

Usage: python scripts/04_evaluate.py [--adapter adapter] [--out results] [--skip-extras]
"""
import unsloth  # noqa: F401  (must be imported before transformers/trl)
import argparse, json, math, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C


def mcnemar_exact(improved, regressed):
    n = improved + regressed
    if n == 0:
        return 1.0
    k = min(improved, regressed)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def evaluate(model, tok, cases, prompts, batch_size):
    texts = C.greedy_completions(model, tok, prompts, batch_size=batch_size)
    rows = []
    for case, text in zip(cases, texts):
        choice, status = C.parse_choice(text)
        rows.append({"case_id": case["case_id"], "reference": case["answer"], "completion": text,
                     "parsed_choice": choice, "status": status, "reward": C.reward(text, case["answer"])})
    return rows


def summarise(rows):
    return {"cases": len(rows), "scorable": sum(r["status"] == "ok" for r in rows),
            "correct": int(sum(r["reward"] for r in rows)),
            "malformed": sum(r["status"] == "malformed" for r in rows),
            "ambiguous": sum(r["status"] == "ambiguous" for r in rows),
            "predicted_letters": dict(Counter(r["parsed_choice"] for r in rows)),
            "most_common_invalid_replies": Counter(r["completion"] for r in rows if r["status"] != "ok").most_common(5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "adapter"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--skip-extras", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    train, calibration, held_out = C.load_splits()
    assert len(held_out) == 240
    model, tok = C.load_model(adapter=args.adapter)
    from unsloth import FastLanguageModel
    try:
        FastLanguageModel.for_inference(model)
    except Exception as e:                                # same kernels for both models either way
        print("for_inference skipped:", repr(e)[:120])
    model.eval()
    prompts = [C.render_prompt(tok, c) for c in held_out]

    def run(bs):
        with model.disable_adapter():
            base = evaluate(model, tok, held_out, prompts, bs)
        ada = evaluate(model, tok, held_out, prompts, bs)
        return base, ada

    base, ada = run(args.batch_size)
    for name, rows in (("base", base), ("adapter", ada)):
        with open(out / f"heldout_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    improved = [i for i in range(240) if base[i]["reward"] == 0 and ada[i]["reward"] == 1]
    regressed = [i for i in range(240) if base[i]["reward"] == 1 and ada[i]["reward"] == 0]
    both_ok = sum(1 for i in range(240) if base[i]["reward"] == 1 and ada[i]["reward"] == 1)
    both_bad = 240 - both_ok - len(improved) - len(regressed)
    rng = np.random.default_rng(C.SEED)
    d = np.array([ada[i]["reward"] - base[i]["reward"] for i in range(240)])
    boot = [d[rng.integers(0, 240, 240)].mean() for _ in range(10000)]
    sb, sa = summarise(base), summarise(ada)
    summary = {
        "decoding": {"mode": "greedy", "max_new_tokens": C.MAX_NEW_TOKENS, "batch_size": args.batch_size,
                     "padding_side": "left", "prompt_template": "Qwen3 chat template, enable_thinking=False"},
        "base": sb, "adapter": sa,
        "accuracy_base": sb["correct"] / 240, "accuracy_adapter": sa["correct"] / 240,
        "wilson95_base": wilson(sb["correct"], 240), "wilson95_adapter": wilson(sa["correct"], 240),
        "incorrect_to_correct": len(improved), "correct_to_incorrect": len(regressed),
        "correct_both": both_ok, "incorrect_both": both_bad,
        "mcnemar_exact_p": mcnemar_exact(len(improved), len(regressed)),
        "accuracy_difference": sa["correct"] / 240 - sb["correct"] / 240,
        "paired_bootstrap95_difference": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "gold_letters": dict(Counter(c["answer"] for c in held_out)),
        "improved_case_ids": [held_out[i]["case_id"] for i in improved],
        "regressed_case_ids": [held_out[i]["case_id"] for i in regressed],
    }
    # accuracy among scorable answers only (separates "answers better" from "answers in the right format")
    for name, rows in (("base", base), ("adapter", ada)):
        sc = [r for r in rows if r["status"] == "ok"]
        summary[f"accuracy_among_scorable_{name}"] = (sum(r["reward"] for r in sc) / len(sc)) if sc else None
    print(json.dumps({k: summary[k] for k in ("incorrect_to_correct", "correct_to_incorrect", "mcnemar_exact_p")}))
    print("base   scorable/correct:", sb["scorable"], sb["correct"], "| adapter:", sa["scorable"], sa["correct"])

    if not args.skip_extras:
        # ---- stability: batch size 1 (no padding at all)
        b1, a1 = run(1)
        same = lambda x, y: sum(1 for p, q in zip(x, y) if p["completion"] == q["completion"])
        summary["batch_size_1_check"] = {
            "base_correct": int(sum(r["reward"] for r in b1)), "adapter_correct": int(sum(r["reward"] for r in a1)),
            "base_scorable": sum(r["status"] == "ok" for r in b1), "adapter_scorable": sum(r["status"] == "ok" for r in a1),
            "base_replies_identical_to_batched": same(base, b1), "adapter_replies_identical_to_batched": same(ada, a1),
            "incorrect_to_correct": sum(1 for i in range(240) if b1[i]["reward"] == 0 and a1[i]["reward"] == 1),
            "correct_to_incorrect": sum(1 for i in range(240) if b1[i]["reward"] == 1 and a1[i]["reward"] == 0)}

        # ---- first-token probabilities of the letters (how much probability mass moved)
        with model.disable_adapter():
            pb = C.letter_probabilities(model, tok, prompts, args.batch_size)
        pa = C.letter_probabilities(model, tok, prompts, args.batch_size)
        def norm_correct(p, ref):
            tot = p["A"] + p["B"] + p["C"]
            return p[ref] / tot if tot > 0 else 0.0
        summary["letter_probabilities"] = {
            "mean_letter_mass_base": float(np.mean([p["mass"] for p in pb])),
            "mean_letter_mass_adapter": float(np.mean([p["mass"] for p in pa])),
            "mean_p_correct_among_letters_base": float(np.mean([norm_correct(p, c["answer"]) for p, c in zip(pb, held_out)])),
            "mean_p_correct_among_letters_adapter": float(np.mean([norm_correct(p, c["answer"]) for p, c in zip(pa, held_out)])),
            "mean_p_correct_token_base": float(np.mean([p[c["answer"]] for p, c in zip(pb, held_out)])),
            "mean_p_correct_token_adapter": float(np.mean([p[c["answer"]] for p, c in zip(pa, held_out)]))}

        # ---- the flipped cases, in detail: letter probabilities and a sampled group of 8 for each model
        details = []
        for i in improved + regressed:
            c = held_out[i]
            torch.manual_seed(C.SEED + i)
            with model.disable_adapter():
                gb = C.sample_completions(model, tok, [prompts[i]], 8, seed=C.SEED + i)[0]
            ga = C.sample_completions(model, tok, [prompts[i]], 8, seed=C.SEED + i)[0]
            details.append({"case_id": c["case_id"], "direction": "improved" if i in improved else "regressed",
                            "findings": c["findings"], "options": c["options"], "reference": c["answer"], "target": c["target"],
                            "base_greedy": base[i]["completion"], "adapter_greedy": ada[i]["completion"],
                            "base_letter_probs": pb[i], "adapter_letter_probs": pa[i],
                            "base_sampled8": gb, "base_sampled8_rewards": [C.reward(t, c["answer"]) for t in gb],
                            "adapter_sampled8": ga, "adapter_sampled8_rewards": [C.reward(t, c["answer"]) for t in ga]})
        json.dump(details, open(out / "heldout_flipped_cases.json", "w"), indent=1)

        # ---- post-training rollout check on the 128 calibration cases (same 4 x 2 setting as calibration)
        cprompts = [C.render_prompt(tok, c) for c in calibration]; crefs = [c["answer"] for c in calibration]
        post = {}
        for label, ctx in (("base", True), ("adapter", False)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            if ctx:
                with model.disable_adapter():
                    passes = [C.sample_completions(model, tok, cprompts, 4, seed=C.SEED if p == 0 else None) for p in range(2)]
            else:
                passes = [C.sample_completions(model, tok, cprompts, 4, seed=C.SEED if p == 0 else None) for p in range(2)]
            torch.cuda.synchronize(); secs = time.perf_counter() - t0
            groups = [[C.reward(t, crefs[i]) for t in g] for comp in passes for i, g in enumerate(comp)]
            stat = [C.parse_choice(t)[1] for comp in passes for g in comp for t in g]
            mixed = sum(1 for g in groups if 1.0 in g and 0.0 in g)
            post[label] = {"groups": len(groups), "mixed_groups": mixed, "mixed_pct": mixed / len(groups),
                           "all_correct_groups": sum(1 for g in groups if all(r == 1.0 for r in g)),
                           "all_zero_groups": sum(1 for g in groups if all(r == 0.0 for r in g)),
                           "scorable_rate": stat.count("ok") / len(stat),
                           "mean_reward": sum(sum(g) for g in groups) / (4 * len(groups)), "sampling_seconds": secs}
        summary["post_training_rollout_check_on_calibration_cases"] = post

    json.dump(summary, open(out / "heldout_summary.json", "w"), indent=1)
    print("saved", out / "heldout_summary.json")


if __name__ == "__main__":
    main()
