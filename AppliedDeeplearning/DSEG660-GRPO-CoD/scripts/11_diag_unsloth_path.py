"""Diagnostic: load the SAVED adapter weights into the Unsloth-patched LoRA model used during training
(get_peft_model with the same config + set_peft_model_state_dict) and measure it like 07/08 do for the PEFT path.

Question: is the gap between training-time rollouts (99% scorable, 7% mixed) and PEFT-path re-sampling (95.5%, 16%)
a numerical difference between the two LoRA code paths with identical weights?
Usage: python scripts/11_diag_unsloth_path.py --mode inference|plain
"""
import unsloth  # noqa: F401
import argparse, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C
from unsloth import FastLanguageModel
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="inference"); args = ap.parse_args()

model, tok = C.load_model()
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=C.SEED)
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
res = set_peft_model_state_dict(model, load_file(str(ROOT / "adapter" / "adapter_model.safetensors")))
missing = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
print("lora keys missing after loading:", len(missing), "| unexpected:", len(getattr(res, "unexpected_keys", [])))
if args.mode == "inference":
    FastLanguageModel.for_inference(model)
model.eval()
train, _, held_out = C.load_splits()
hp = [C.render_prompt(tok, c) for c in held_out]
with model.disable_adapter():
    tb = C.greedy_completions(model, tok, hp, 16)
ta = C.greedy_completions(model, tok, hp, 16)
sc = lambda ts: sum(C.parse_choice(t)[1] == "ok" for t in ts)
co = lambda ts: int(sum(C.reward(t, c["answer"]) for t, c in zip(ts, held_out)))
i2c = sum(1 for a, b, c in zip(tb, ta, held_out) if C.reward(a, c["answer"]) == 0 and C.reward(b, c["answer"]) == 1)
c2i = sum(1 for a, b, c in zip(tb, ta, held_out) if C.reward(a, c["answer"]) == 1 and C.reward(b, c["answer"]) == 0)
tp = [C.render_prompt(tok, c) for c in train]
rows = C.sample_completions(model, tok, tp, 4, seed=C.SEED)
rew = [[C.reward(t, train[i]["answer"]) for t in g] for i, g in enumerate(rows)]
st = [C.parse_choice(t)[1] for g in rows for t in g]
out = {"mode": args.mode, "lora_keys_missing": len(missing),
       "heldout_greedy": {"base_scorable": sc(tb), "base_correct": co(tb), "adapter_scorable": sc(ta), "adapter_correct": co(ta),
                          "incorrect_to_correct": i2c, "correct_to_incorrect": c2i},
       "adapter_rollouts_480_cases_4_samples_T1": {"scorable_rate": st.count("ok") / len(st),
           "mixed_pct": sum(1 for r in rew if 1.0 in r and 0.0 in r) / len(rew), "mean_reward": sum(map(sum, rew)) / (4 * len(rew))}}
json.dump(out, open(ROOT / "results" / f"diag_unsloth_path_{args.mode}.json", "w"), indent=1)
print("RESULT", json.dumps(out))
