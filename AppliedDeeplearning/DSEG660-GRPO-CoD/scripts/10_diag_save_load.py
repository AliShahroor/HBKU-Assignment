"""Diagnostic: is the saved adapter the same policy as the in-memory trained model?

Trains a few GRPO steps (a deliberately large learning rate so the LoRA weights are clearly non-zero; scratch only),
then compares first-token letter probabilities on 128 prompts from:
  (a) the in-memory model, eval mode          (b) the in-memory model, train mode + bf16 autocast (as during GRPO)
  (c) the adapter after save_pretrained -> PeftModel.from_pretrained on a fresh 4-bit base
"""
import unsloth  # noqa: F401
import json, sys, tempfile
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C
from unsloth import FastLanguageModel

model, tok = C.load_model()
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=C.SEED)
train, _, _ = C.load_splits()
order = json.load(open(ROOT / "results" / "train_case_order.json"))["order"]; by = {c["case_id"]: c for c in train}
cases = [by[i] for i in order[:30 * 8]]
from datasets import Dataset
ds = Dataset.from_list([{"prompt": C.render_prompt(tok, c), "answer": c["answer"], "case_id": c["case_id"]} for c in cases])
def rf(prompts, completions, answer, **kw): return [C.reward(t, a) for t, a in zip(completions, answer)]
from trl import GRPOConfig, GRPOTrainer
bf16 = torch.cuda.is_bf16_supported()
cfg = GRPOConfig(output_dir="/tmp/grpo_diag2", max_steps=30, seed=C.SEED, learning_rate=5e-5, optim="adamw_8bit", max_grad_norm=0.1,
                 logging_steps=100, report_to="none", save_strategy="no", per_device_train_batch_size=32, num_generations=4,
                 max_completion_length=3, temperature=1.0, top_p=1.0, top_k=0, shuffle_dataset=False, loss_type="grpo", beta=0.0,
                 bf16=bf16, fp16=not bf16)
GRPOTrainer(model=model, processing_class=tok, reward_funcs=[rf], args=cfg, train_dataset=ds).train()

prompts = [C.render_prompt(tok, c) for c in train[:128]]
def probs(m):
    return np.array([[p["A"], p["B"], p["C"], p["mass"]] for p in C.letter_probabilities(m, tok, prompts, 16)])
lora_dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" in n})
model.eval(); p_eval = probs(model)
model.train()
with torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16):
    p_train = probs(model)
model.eval()
d = Path(tempfile.mkdtemp()); model.save_pretrained(str(d))
saved = json.load(open(d / "adapter_config.json"))
from safetensors import safe_open
with safe_open(str(d / "adapter_model.safetensors"), "pt") as f:
    keys = list(f.keys()); saved_dtype = str(f.get_tensor(keys[0]).dtype)
base2, _ = C.load_model()
from peft import PeftModel
m2 = PeftModel.from_pretrained(base2, str(d)); m2.eval(); p_load = probs(m2)
base_only = None
with m2.disable_adapter(): base_only = probs(m2)
mad = lambda a, b: float(np.abs(a - b).max())
res = {"lora_param_dtypes_in_memory": lora_dtypes, "saved_tensor_dtype": saved_dtype, "n_saved_tensors": len(keys),
       "max_abs_prob_diff": {"in_memory_eval_vs_saved_loaded": mad(p_eval, p_load), "in_memory_eval_vs_train_mode_autocast": mad(p_eval, p_train),
                             "in_memory_eval_vs_base_only": mad(p_eval, base_only)},
       "mean_letter_mass": {"in_memory_eval": float(p_eval[:, 3].mean()), "train_mode_autocast": float(p_train[:, 3].mean()),
                            "saved_loaded": float(p_load[:, 3].mean()), "base_only": float(base_only[:, 3].mean())},
       "greedy_first_letter_agreement_eval_vs_loaded": float((p_eval[:, :3].argmax(1) == p_load[:, :3].argmax(1)).mean())}
json.dump(res, open(ROOT / "results" / "diag_save_load.json", "w"), indent=1)
print("RESULT", json.dumps(res))
