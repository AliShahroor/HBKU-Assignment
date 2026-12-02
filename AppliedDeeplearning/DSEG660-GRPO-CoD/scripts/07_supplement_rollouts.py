"""Supplementary diagnostic: are the 128 calibration cases representative of the 480-case training pool?

Samples 4 answers per case (T=1.0, top-p=1.0, 3-token cap, seed 660) for ALL 480 training-pool cases with the
pretrained model and with the trained adapter, and reports scorable rate, mixed-group share and mean reward
separately for the 128 calibration cases and the other 352 cases. Also prints the sampling settings that TRL's
GRPOTrainer ends up with (transformers fills only unset generation values from the model's own config).
"""
import unsloth  # noqa: F401
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C
from transformers import GenerationConfig

base_gc = GenerationConfig.from_pretrained(C.MODEL, revision=C.REVISION)
gc = GenerationConfig(max_new_tokens=3, do_sample=True, temperature=C.TEMPERATURE, top_p=C.TOP_P, top_k=C.TOP_K,
                      min_p=None, repetition_penalty=1.0)
gc.update(**base_gc.to_dict(), defaults_only=True, allow_custom_entries=True)
trl_settings = {"temperature": gc.temperature, "top_p": gc.top_p, "top_k": gc.top_k, "do_sample": gc.do_sample,
                "qwen3_own_defaults_not_used": {"temperature": base_gc.temperature, "top_p": base_gc.top_p, "top_k": base_gc.top_k}}
print("effective GRPOTrainer rollout settings:", trl_settings)

train, calibration, _ = C.load_splits()
cal_ids = {c["case_id"] for c in calibration}
model, tok = C.load_model(adapter=ROOT / "adapter")
from unsloth import FastLanguageModel
FastLanguageModel.for_inference(model); model.eval()
prompts = [C.render_prompt(tok, c) for c in train]

def stats(rows, idx):
    groups = [rows[i] for i in idx]
    rew = [[C.reward(t, train[i]["answer"]) for t in g] for i, g in zip(idx, groups)]
    st = [C.parse_choice(t)[1] for g in groups for t in g]
    mixed = sum(1 for r in rew if 1.0 in r and 0.0 in r)
    return {"cases": len(idx), "groups": len(rew), "mixed_groups": mixed, "mixed_pct": mixed / len(rew),
            "all_correct_groups": sum(1 for r in rew if all(x == 1.0 for x in r)),
            "all_zero_groups": sum(1 for r in rew if all(x == 0.0 for x in r)),
            "scorable_rate": st.count("ok") / len(st), "mean_reward": sum(map(sum, rew)) / (4 * len(rew))}

cal_idx = [i for i, c in enumerate(train) if c["case_id"] in cal_ids]
oth_idx = [i for i, c in enumerate(train) if c["case_id"] not in cal_ids]
out = {"trl_rollout_settings": trl_settings, "sampling": "4 answers per case, T=1.0, top_p=1.0, top_k off, 3 tokens, seed 660", "models": {}}
for label in ("base", "adapter"):
    if label == "base":
        with model.disable_adapter():
            rows = C.sample_completions(model, tok, prompts, 4, seed=C.SEED)
    else:
        rows = C.sample_completions(model, tok, prompts, 4, seed=C.SEED)
    out["models"][label] = {"calibration_cases": stats(rows, cal_idx), "other_training_cases": stats(rows, oth_idx),
                            "all_480": stats(rows, list(range(len(train))))}
    for k, v in out["models"][label].items():
        print(label, k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()})
json.dump(out, open(ROOT / "results" / "rollout_by_subset.json", "w"), indent=1)
