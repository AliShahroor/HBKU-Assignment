"""Robustness check: does the adapter behave the same outside Unsloth's inference mode?

Backends (each run in its own process so Unsloth's patches never leak into the plain run):
  unsloth_inference : Unsloth load + FastLanguageModel.for_inference   (what 04_evaluate.py uses)
  unsloth_plain     : Unsloth load, no for_inference
  hf_plain          : plain transformers + bitsandbytes NF4 + PEFT, no Unsloth import at all
For each: greedy held-out result for base (adapter disabled) and adapter, and 4-sample rollouts of the adapter on
all 480 training cases (scorable rate, mixed-group share).
Usage: python scripts/08_check_backends.py --backend hf_plain
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--backend", required=True); args = ap.parse_args()
if args.backend.startswith("unsloth"):
    import unsloth  # noqa: F401
import torch
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C

if args.backend == "hf_plain":
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(C.MODEL, revision=C.REVISION); tok.padding_side = "left"
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL, revision=C.REVISION, quantization_config=q, dtype=dt, device_map={"": 0})
    model = PeftModel.from_pretrained(model, str(ROOT / "adapter"))
else:
    model, tok = C.load_model(adapter=ROOT / "adapter")
    if args.backend == "unsloth_inference":
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
model.eval()

train, calibration, held_out = C.load_splits()
hp = [C.render_prompt(tok, c) for c in held_out]
def greedy(rows_prompts):
    return C.greedy_completions(model, tok, rows_prompts, batch_size=16)
with model.disable_adapter():
    tb = greedy(hp)
ta = greedy(hp)
def summ(texts):
    st = [C.parse_choice(t)[1] for t in texts]
    return {"scorable": st.count("ok"), "correct": int(sum(C.reward(t, c["answer"]) for t, c in zip(texts, held_out)))}
sb, sa = summ(tb), summ(ta)
i2c = sum(1 for t1, t2, c in zip(tb, ta, held_out) if C.reward(t1, c["answer"]) == 0 and C.reward(t2, c["answer"]) == 1)
c2i = sum(1 for t1, t2, c in zip(tb, ta, held_out) if C.reward(t1, c["answer"]) == 1 and C.reward(t2, c["answer"]) == 0)
tp = [C.render_prompt(tok, c) for c in train]
rows = C.sample_completions(model, tok, tp, 4, seed=C.SEED)
rew = [[C.reward(t, train[i]["answer"]) for t in g] for i, g in enumerate(rows)]
st = [C.parse_choice(t)[1] for g in rows for t in g]
out = {"backend": args.backend, "heldout_greedy": {"base": sb, "adapter": sa, "incorrect_to_correct": i2c, "correct_to_incorrect": c2i},
       "adapter_rollouts_480_cases_4_samples_T1": {"scorable_rate": st.count("ok") / len(st),
           "mixed_pct": sum(1 for r in rew if 1.0 in r and 0.0 in r) / len(rew), "mean_reward": sum(map(sum, rew)) / (4 * len(rew))},
       "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__}}
json.dump(out, open(ROOT / "results" / f"backend_check_{args.backend}.json", "w"), indent=1)
print(json.dumps(out))
