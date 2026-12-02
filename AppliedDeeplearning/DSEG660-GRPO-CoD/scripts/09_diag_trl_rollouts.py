"""Diagnostic: what does TRL's own rollout pipeline produce from the SAVED adapter, with the learning rate at zero?

Replays the cases of the last 40 training steps (steps 161-200 of the recorded order) through GRPOTrainer with
learning_rate = 0, so the policy cannot change, and logs scorable rate / mixed groups. Compare with the same steps
of the real run (results/grpo_train_steps.jsonl) and with independent re-sampling (07_supplement_rollouts.py).
"""
import unsloth  # noqa: F401
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C

P, G, FIRST, LAST = 8, 4, 160, 200
order = json.load(open(ROOT / "results" / "train_case_order.json"))["order"]
train, _, _ = C.load_splits(); by_id = {c["case_id"]: c for c in train}
cases = [by_id[i] for i in order[FIRST * P:LAST * P]]
model, tok = C.load_model()
from peft import PeftModel
model = PeftModel.from_pretrained(model, str(ROOT / "adapter"), is_trainable=True)
from datasets import Dataset
ds = Dataset.from_list([{"prompt": C.render_prompt(tok, c), "answer": c["answer"], "case_id": c["case_id"]} for c in cases])
log = []
def verifier_reward(prompts, completions, answer, case_id, **kw):
    r = [C.reward(t, a) for t, a in zip(completions, answer)]
    s = [C.parse_choice(t)[1] for t in completions]
    g = [r[i:i + G] for i in range(0, len(r), G)]
    log.append({"mixed": sum(1 for x in g if 1.0 in x and 0.0 in x), "groups": len(g), "reward": sum(r) / len(r), "scorable": s.count("ok") / len(s)})
    return r
from trl import GRPOConfig, GRPOTrainer
bf16 = torch.cuda.is_bf16_supported()
cfg = GRPOConfig(output_dir="/tmp/grpo_diag", max_steps=LAST - FIRST, seed=C.SEED, learning_rate=0.0, weight_decay=0.0,
                 lr_scheduler_type="constant", optim="adamw_8bit", logging_steps=100, report_to="none", save_strategy="none" if False else "no",
                 per_device_train_batch_size=G * P, gradient_accumulation_steps=1, num_generations=G, max_completion_length=C.MAX_NEW_TOKENS,
                 temperature=C.TEMPERATURE, top_p=C.TOP_P, top_k=C.TOP_K, shuffle_dataset=False, loss_type="grpo", scale_rewards="group",
                 beta=0.0, bf16=bf16, fp16=not bf16)
GRPOTrainer(model=model, processing_class=tok, reward_funcs=[verifier_reward], args=cfg, train_dataset=ds).train()
n = len(log)
real = [json.loads(l) for l in open(ROOT / "results" / "grpo_train_steps.jsonl")][FIRST:LAST]
mean = lambda xs: sum(xs) / len(xs)
res = {"steps": n,
       "trl_pipeline_lr0_from_saved_adapter": {"scorable": mean([x["scorable"] for x in log]), "mixed_pct": mean([x["mixed"] / x["groups"] for x in log]), "mean_reward": mean([x["reward"] for x in log])},
       "original_run_same_steps": {"scorable": mean([x["scorable_rate"] for x in real]), "mixed_pct": mean([x["mixed_groups"] / x["groups"] for x in real]), "mean_reward": mean([x["mean_reward"] for x in real])}}
json.dump(res, open(ROOT / "results" / "diag_trl_rollouts_lr0.json", "w"), indent=1)
print("RESULT", json.dumps(res))
