"""One GRPO run (Unsloth + TRL), 4-bit LoRA on Qwen/Qwen3-1.7B, binary verifier reward.

Group size comes from the calibration result. Completions are capped at 3 tokens. 200 optimizer steps.
Training cases: each epoch is a seeded random permutation of the whole 480-case training pool; every step takes
the next 8 cases of the permutation (8 cases x group size 4 = 32 completions per step). 200 steps use 1,600 case
visits = 3 full passes over the pool + the first 160 cases of a 4th permutation. The exact order is saved.

Usage: python scripts/03_train_grpo.py            (full run, writes ./adapter and ./results)
       python scripts/03_train_grpo.py --smoke    (6 steps, writes only to a scratch folder)
"""
import unsloth  # noqa: F401  (must be imported before transformers/trl)
import argparse, json, platform, random, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--group-size", type=int, default=None, help="default: the size chosen by 02_calibrate.py")
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--scale-rewards", choices=["group", "none"], default="group", help="advantage scaling: divide by the group std (default) or not")
    ap.add_argument("--beta", type=float, default=0.0, help="KL penalty weight (default 0 = no KL term)")
    ap.add_argument("--tag", default=None, help="extra experiment: write to results/extra/<tag>, extra_adapters/<tag>")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scratch", default=None)
    args = ap.parse_args()

    if args.group_size is None:
        args.group_size = json.load(open(ROOT / "results" / "calibration.json"))["chosen_group_size"]
    G, P = args.group_size, args.prompts_per_step
    if args.smoke:
        args.steps = min(args.steps, 6)
        out_dir = Path(args.scratch or "/tmp/grpo_smoke"); out_dir.mkdir(parents=True, exist_ok=True)
        res_dir, adapter_dir = out_dir, out_dir / "adapter"
    elif args.tag:
        res_dir, adapter_dir = ROOT / "results" / "extra" / args.tag, ROOT / "extra_adapters" / args.tag
        res_dir.mkdir(parents=True, exist_ok=True); adapter_dir.mkdir(parents=True, exist_ok=True)
    else:
        res_dir, adapter_dir = ROOT / "results", ROOT / "adapter"

    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED); torch.cuda.manual_seed_all(C.SEED)
    torch.cuda.reset_peak_memory_stats()
    t_script = time.perf_counter()

    # ------------------------------------------------------------------ model: 4-bit base + LoRA
    from unsloth import FastLanguageModel
    model, tok = C.load_model()
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=C.SEED)

    # ------------------------------------------------------------------ training cases (recorded)
    train, calibration, held_out = C.load_splits()
    rng = random.Random(C.SEED)
    visits_needed = args.steps * P
    order = []
    while len(order) < visits_needed:
        perm = list(range(len(train)))
        rng.shuffle(perm)                           # one epoch = one seeded permutation of the whole pool
        order += perm
    order = order[:visits_needed]
    selected = [train[i] for i in order]
    assert all(len({c["case_id"] for c in selected[s * P:(s + 1) * P]}) == P for s in range(args.steps)), \
        "a case appears twice inside one step"
    from collections import Counter
    visits = Counter(c["case_id"] for c in selected)
    json.dump({"method": "each epoch is a random permutation (random.Random(660)) of all 480 training-pool cases; "
                         f"step s uses cases [{P}*s, {P}*s+{P}) of the concatenated permutations",
               "seed": C.SEED, "prompts_per_step": P, "group_size": G, "steps": args.steps,
               "case_visits": visits_needed, "distinct_cases_used": len(visits),
               "visits_per_case_min_max": [min(visits.values()), max(visits.values())],
               "calibration_cases_among_used": sum(1 for cid in visits if cid in set(json.load(open(C.DATA / 'calibration-case-ids.json')))),
               "order": [c["case_id"] for c in selected]},
              open(res_dir / "train_case_order.json", "w"))

    from datasets import Dataset
    ds = Dataset.from_list([{"prompt": C.render_prompt(tok, c), "answer": c["answer"], "case_id": c["case_id"]}
                            for c in selected])

    # ------------------------------------------------------------------ reward + per-step logging
    step_log = open(res_dir / "grpo_train_steps.jsonl", "w")
    call = {"n": 0}

    def verifier_reward(prompts, completions, answer, case_id, **kwargs):
        rewards = [C.reward(text, ref) for text, ref in zip(completions, answer)]
        status = [C.parse_choice(text)[1] for text in completions]
        groups = [rewards[i:i + G] for i in range(0, len(rewards), G)]
        mixed = sum(1 for g in groups if 1.0 in g and 0.0 in g)
        state = kwargs.get("trainer_state")
        step_log.write(json.dumps({
            "call": call["n"], "global_step": getattr(state, "global_step", None),
            "case_ids": [case_id[i] for i in range(0, len(case_id), G)], "groups": len(groups), "mixed_groups": mixed,
            "mean_reward": sum(rewards) / len(rewards), "scorable_rate": status.count("ok") / len(status),
            "completions_sample": completions[:G]}) + "\n"); step_log.flush()
        call["n"] += 1
        return rewards

    # ------------------------------------------------------------------ GRPO config
    from trl import GRPOConfig, GRPOTrainer
    bf16 = C.use_bf16()
    cfg = GRPOConfig(
        output_dir=str(res_dir / "grpo_output"), max_steps=args.steps, seed=C.SEED,
        learning_rate=args.lr, weight_decay=0.1, warmup_ratio=0.1, lr_scheduler_type="cosine",
        optim="adamw_8bit", max_grad_norm=0.1, logging_steps=1, report_to="none", save_strategy="no",
        per_device_train_batch_size=G * P, gradient_accumulation_steps=1,       # completions per optimizer step
        num_generations=G, max_completion_length=C.MAX_NEW_TOKENS,
        temperature=C.TEMPERATURE, top_p=C.TOP_P, top_k=C.TOP_K, repetition_penalty=1.0,
        shuffle_dataset=False,                                                    # keep the recorded case order
        loss_type="grpo", scale_rewards=args.scale_rewards, beta=args.beta,                        # original GRPO objective; group-std advantages; no KL term
        bf16=bf16, fp16=not bf16, num_iterations=1)
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[verifier_reward], args=cfg, train_dataset=ds)

    t0 = time.perf_counter()
    torch.cuda.synchronize()
    trainer.train()
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0

    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    step_log.close()

    import transformers, trl, peft, bitsandbytes
    meta = {
        "smoke_test": args.smoke, "model": C.MODEL, "revision": C.REVISION, "seed": C.SEED,
        "quantisation": "bitsandbytes NF4 4-bit base, LoRA adapter trained in " + ("bf16" if bf16 else "fp16"),
        "lora": {"r": 16, "alpha": 32, "dropout": 0.0, "bias": "none",
                 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "group_size": G, "prompts_per_step": P, "completions_per_step": G * P, "steps": args.steps,
        "max_completion_tokens": C.MAX_NEW_TOKENS, "temperature": C.TEMPERATURE, "top_p": C.TOP_P, "top_k": C.TOP_K,
        "learning_rate": args.lr, "lr_scheduler": "cosine", "warmup_ratio": 0.1, "weight_decay": 0.1,
        "optimizer": "adamw_8bit", "max_grad_norm": 0.1, "beta_kl": cfg.beta, "loss_type": cfg.loss_type,
        "scale_rewards": cfg.scale_rewards, "num_iterations": 1,
        "training_wall_time_seconds_including_rollouts": train_seconds,
        "script_wall_time_seconds_including_model_load_and_save": time.perf_counter() - t_script,
        "peak_allocated_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_reserved_gpu_memory_GB": torch.cuda.max_memory_reserved() / 1e9,
        "memory_note": "peak since process start (model load + training + save)",
        "hardware": {"gpu": torch.cuda.get_device_name(0), "gpu_memory_GB": torch.cuda.get_device_properties(0).total_memory / 1e9,
                     "driver_cuda_runtime": torch.version.cuda},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__, "bitsandbytes": bitsandbytes.__version__,
                     "unsloth": __import__("unsloth").__version__},
        "log_history": trainer.state.log_history,
    }
    json.dump(meta, open(res_dir / "train_meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "log_history"}, indent=1))


if __name__ == "__main__":
    main()
