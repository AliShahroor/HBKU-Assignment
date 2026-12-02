"""EXTRA (not required by the lab): is GRPO's gain format or diagnosis?

For the base model (adapter disabled) and a trained adapter, in the same process, on the 240 held-out cases:
  * forced choice: the probability of the letters A / B / C at the answer position, argmax = the model's pick.
    This ignores whether the model would have written prose first, so it measures the preference between the three
    diagnoses, not the answer format. Two phrasings:
      bare     : the normal prompt; the next token is the first token of the reply
      natural  : the normal prompt followed by "The most likely diagnosis is option"; the next token is " A"/" B"/" C"
  * all three cyclic rotations of the options (the correct diagnosis moves between A, B, C), to measure position bias
  * diagnosis consistency: how often the model picks the same diagnosis in all three rotations
  * the 3-token greedy result of the lab protocol, as a cross-check

Usage: [COD_MODEL=... COD_REVISION=... COD_SEED=...] python scripts/12_format_free_analysis.py --adapter DIR --out FILE.json
"""
import unsloth  # noqa: F401  (must be imported before transformers/trl)
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C

NATURAL_PREFIX = "Option"      # chosen by 13_prefix_probe.py (highest letter mass on training cases)


def rotate(case, rot):
    opts = case["options"]
    new = opts[rot:] + opts[:rot]
    return {**case, "options": new, "answer": "ABC"[("ABC".index(case["answer"]) - rot) % 3]}


def next_probs(model, tok, prompts, ids, batch_size=16):
    """Probabilities (over the whole vocabulary) of three candidate next tokens, as an (n, 3) array."""
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        out.append(torch.softmax(logits, dim=-1)[:, ids].cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _, _, held = C.load_splits()
    model, tok = C.load_model(adapter=args.adapter)
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)
    model.eval()

    bare_ids = [tok.encode(L, add_special_tokens=False) for L in C.LETTERS]
    spaced_ids = [tok.encode(" " + L, add_special_tokens=False) for L in C.LETTERS]
    assert all(len(x) == 1 for x in bare_ids + spaced_ids), "letters must be single tokens"
    ids = {"bare": [x[0] for x in bare_ids], "natural": [x[0] for x in spaced_ids]}

    rotated = [[rotate(c, r) for c in held] for r in range(3)]
    prompts = {"bare": [[C.render_prompt(tok, c) for c in rs] for rs in rotated]}
    prompts["natural"] = [[p + NATURAL_PREFIX for p in ps] for ps in prompts["bare"]]

    res = {"model": C.MODEL, "revision": C.REVISION, "seed": C.SEED, "adapter": str(args.adapter),
           "natural_prefix": NATURAL_PREFIX, "chance_accuracy": 1 / 3, "forced_choice": {}}

    for variant in ("bare", "natural"):
        res["forced_choice"][variant] = {}
        for who in ("base", "adapter"):
            per_rot_probs, per_rot_pred = [], []
            for r in range(3):
                if who == "base":
                    with model.disable_adapter():
                        p = next_probs(model, tok, prompts[variant][r], ids[variant])
                else:
                    p = next_probs(model, tok, prompts[variant][r], ids[variant])
                per_rot_probs.append(p)
                per_rot_pred.append(p.argmax(1))
            gold = [np.array(["ABC".index(c["answer"]) for c in rs]) for rs in rotated]
            correct = [(per_rot_pred[r] == gold[r]) for r in range(3)]
            mass = per_rot_probs[0].sum(1)
            norm = [per_rot_probs[r] / np.clip(per_rot_probs[r].sum(1, keepdims=True), 1e-12, None) for r in range(3)]
            # the diagnosis picked in each rotation, as an index into the ORIGINAL option order
            diag = [(per_rot_pred[r] + r) % 3 for r in range(3)]
            consistent = float(np.mean((diag[0] == diag[1]) & (diag[1] == diag[2])))
            pos_share = np.bincount(np.concatenate(per_rot_pred), minlength=3) / (3 * len(held))
            res["forced_choice"][variant][who] = {
                "rotation0_correct": int(correct[0].sum()), "rotation0_n": len(held),
                "all_rotations_correct": int(sum(c.sum() for c in correct)), "all_rotations_n": 3 * len(held),
                "per_rotation_correct": [int(c.sum()) for c in correct],
                "mean_p_gold_rotation0": float(norm[0][np.arange(len(held)), gold[0]].mean()),
                "predicted_position_share_A_B_C": [float(x) for x in pos_share],
                "same_diagnosis_in_all_3_rotations": consistent,
                "letter_mass_rotation0": float(mass.mean())}

    # cross-check: the lab protocol (greedy, 3 tokens, batch 16, rotation 0)
    p0 = prompts["bare"][0]
    with model.disable_adapter():
        tb = C.greedy_completions(model, tok, p0, 16)
    ta = C.greedy_completions(model, tok, p0, 16)
    sc = lambda ts: sum(C.parse_choice(t)[1] == "ok" for t in ts)
    co = lambda ts: int(sum(C.reward(t, c["answer"]) for t, c in zip(ts, held)))
    res["greedy_3token_protocol"] = {"base": {"scorable": sc(tb), "correct": co(tb)}, "adapter": {"scorable": sc(ta), "correct": co(ta)},
                                     "incorrect_to_correct": sum(1 for x, y, c in zip(tb, ta, held) if C.reward(x, c["answer"]) == 0 and C.reward(y, c["answer"]) == 1),
                                     "correct_to_incorrect": sum(1 for x, y, c in zip(tb, ta, held) if C.reward(x, c["answer"]) == 1 and C.reward(y, c["answer"]) == 0)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main()
