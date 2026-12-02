"""Shared code for the DSEG660 GRPO lab: data, prompt, verifier, model loading, generation helpers.

Everything that must stay identical across calibration, training and evaluation lives here:
the prompt template, the Qwen non-thinking chat template, the sampling settings and the verifier.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# ---------------------------------------------------------------- fixed experiment settings
import os
MODEL = os.environ.get("COD_MODEL", "Qwen/Qwen3-1.7B")           # extra experiments override model, revision and seed
REVISION = os.environ.get("COD_REVISION", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
if ("COD_MODEL" in os.environ) != ("COD_REVISION" in os.environ):
    raise SystemExit("set COD_MODEL and COD_REVISION together (every model is pinned to a revision)")
SEED = int(os.environ.get("COD_SEED", "660"))
MAX_NEW_TOKENS = 3            # completion cap used for calibration, training and evaluation
TEMPERATURE = 1.0             # sampling (calibration and GRPO rollouts); greedy for evaluation
TOP_P = 1.0
TOP_K = 0                     # 0 = top-k filtering disabled (same as TRL's default)
LETTERS = ("A", "B", "C")


# ---------------------------------------------------------------- data
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_splits():
    train = load_jsonl(DATA / "train.jsonl")
    held_out = load_jsonl(DATA / "held-out.jsonl")
    cal_ids = json.load(open(DATA / "calibration-case-ids.json"))
    by_id = {c["case_id"]: c for c in train}
    calibration = [by_id[i] for i in cal_ids]          # exact IDs and order from the course file
    return train, calibration, held_out


# ---------------------------------------------------------------- prompt
def user_message(case):
    """Findings and labelled options (A, B, C in file order). The reference letter is never shown."""
    lines = ["Clinical findings:"]
    lines += [f"- {f}" for f in case["findings"]]
    lines.append("")
    lines.append("Options:")
    lines += [f"{letter}. {opt}" for letter, opt in zip(LETTERS, case["options"])]
    lines.append("")
    lines.append("Which diagnosis is most likely? Reply with only the letter A, B, or C.")
    return "\n".join(lines)


def render_prompt(tokenizer, case):
    """Qwen3 chat template in NON-thinking mode (empty think block is part of the prompt)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(case)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


# ---------------------------------------------------------------- verifier
# A reply is scorable iff it contains exactly ONE distinct choice among A, B, C.
#   * a choice is a standalone uppercase A/B/C (not inside a word, number or hyphenated term);
#   * the English article "A" (sentence-initial "A" followed by a lowercase word other than
#     "or"/"and") is not a choice, so "A patient with ..." is malformed, not answer A;
#   * a reply that is nothing but one letter in any case ("b", "(c)") is accepted;
#   * the same letter repeated ("B B") is still one choice; two different letters ("A or B",
#     "B, C", "Both A and C") are ambiguous.
_CHOICE = re.compile(r"(?<![A-Za-z0-9-])([ABC])(?![A-Za-z0-9]|-[A-Za-z0-9])")
_WRAP = " \t\r\n\"'`*_()[]{}<>.,:;!?"


def _is_article_a(text, match):
    if match.group(1) != "A":
        return False
    before = text[:match.start()].rstrip(" \t*_\"'`([{")
    sentence_start = before == "" or before[-1] in ".!?:\n"
    if not sentence_start:
        return False
    return re.match(r"\s+(?!(?:or|and)\b)[a-z]", text[match.end():]) is not None


def parse_choice(completion):
    """Return (choice, status): choice in {'A','B','C',None}; status in {'ok','malformed','ambiguous'}."""
    if not isinstance(completion, str):
        return None, "malformed"
    text = completion.strip()
    if not text:
        return None, "malformed"
    core = text.strip(_WRAP)
    if len(core) == 1 and core.upper() in LETTERS:
        return core.upper(), "ok"
    letters = {m.group(1) for m in _CHOICE.finditer(text) if not _is_article_a(text, m)}
    if len(letters) == 1:
        return next(iter(letters)), "ok"
    return None, ("ambiguous" if len(letters) > 1 else "malformed")


def reward(completion, reference):
    """Binary reward: 1.0 if exactly one unambiguous choice that equals the reference letter, else 0.0."""
    choice, status = parse_choice(completion)
    return 1.0 if (status == "ok" and choice == reference) else 0.0


# ---------------------------------------------------------------- model loading
def use_bf16():
    """bf16 when the GPU supports it, otherwise fp16 (T4). COD_DTYPE=float16 forces fp16 to test the T4 code path."""
    import torch
    if os.environ.get("COD_DTYPE", "").lower() == "float16":
        return False
    return torch.cuda.is_bf16_supported()


def load_model(adapter=None, dtype=None):
    """4-bit (bitsandbytes NF4) Qwen/Qwen3-1.7B at the pinned revision via Unsloth.

    use_exact_model_name=True stops Unsloth from swapping in its own mirror (which ignores the revision).
    If `adapter` is given, the saved LoRA adapter is attached to the same 4-bit base.
    """
    import torch
    from unsloth import FastLanguageModel
    if dtype is None:
        dtype = torch.bfloat16 if use_bf16() else torch.float16                       # T4: float16
    model, tok = FastLanguageModel.from_pretrained(
        model_name=MODEL, revision=REVISION, use_exact_model_name=True,
        max_seq_length=1024, dtype=dtype, load_in_4bit=True, fast_inference=False)
    tok.padding_side = "left"                      # required for batched generation
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    return model, tok


# ---------------------------------------------------------------- generation helpers
def _encode(tok, prompts, device="cuda"):
    return tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)


def sample_completions(model, tok, prompts, k, seed=None, batch_size=16):
    """Sample k completions per prompt (3-token cap, fixed temperature/top-p). Returns list[list[str]]."""
    import torch
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = _encode(tok, prompts[i:i + batch_size])
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                                 top_p=TOP_P, top_k=TOP_K, repetition_penalty=1.0, num_return_sequences=k,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        out += [texts[j * k:(j + 1) * k] for j in range(new.shape[0] // k)]
    return out


def greedy_completions(model, tok, prompts, batch_size=16):
    """Greedy decoding with the same 3-token cap. Returns list[str]."""
    import torch
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = _encode(tok, prompts[i:i + batch_size])
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def letter_probabilities(model, tok, prompts, batch_size=16):
    """First-token probabilities of the letters A/B/C (softmax over all tokens, then letters picked out).

    Returns list of dicts {A, B, C, mass} where `mass` is the total probability on the three letter tokens.
    """
    import torch
    ids = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
    assert all(len(i) == 1 for i in ids), "letters must be single tokens"
    ids = [i[0] for i in ids]
    res = []
    for i in range(0, len(prompts), batch_size):
        enc = _encode(tok, prompts[i:i + batch_size])
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        probs = torch.softmax(logits, dim=-1)[:, ids].cpu().tolist()
        for p in probs:
            res.append({"A": p[0], "B": p[1], "C": p[2], "mass": sum(p)})
    return res
