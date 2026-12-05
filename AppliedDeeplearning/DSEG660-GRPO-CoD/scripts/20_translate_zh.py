"""EXTRA: translate the 240 held-out cases (findings and the three options) into Simplified Chinese with Qwen3-14B (non-thinking,
greedy, 4-bit). The reference letter and the option order are kept. The translation is machine-made and was only spot-checked.
Usage: CUDA_VISIBLE_DEVICES=1 python scripts/20_translate_zh.py"""
import json, re, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
ROOT = Path(__file__).resolve().parents[1]
MODEL, REV = "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"
cases = [json.loads(l) for l in open(ROOT / "data" / "held-out.jsonl")]
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, device_map={"": 0}, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))

def prompt(c):
    payload = json.dumps({"findings": c["findings"], "options": c["options"]}, ensure_ascii=False)
    msg = ("Translate the following clinical findings and diagnosis names into Simplified Chinese. Use standard Chinese medical terminology "
           "(for a disease name use its established Chinese name). Keep the same number of items in the same order. Reply with JSON only, "
           'in the form {"findings": [...], "options": [...]}, no explanation.\n\n' + payload)
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

def parse(text, c):
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try: d = json.loads(m.group(0))
    except Exception: return None
    if len(d.get("findings", [])) != len(c["findings"]) or len(d.get("options", [])) != 3: return None
    if not all(isinstance(x, str) and x.strip() for x in d["findings"] + d["options"]): return None
    return d

out, todo = {}, list(range(len(cases)))
for attempt in range(3):
    for i in range(0, len(todo), 8):
        idx = todo[i:i + 8]
        enc = tok([prompt(cases[j]) for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=500, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, t in zip(idx, texts):
            d = parse(t, cases[j])
            if d: out[j] = d
        print(f"attempt {attempt} {min(i + 8, len(todo))}/{len(todo)} done, translated {len(out)}", flush=True)
    todo = [j for j in range(len(cases)) if j not in out]
    if not todo: break
    print("retrying", len(todo), flush=True)
with open(ROOT / "results" / "extra" / "zh" / "held_out_zh.jsonl", "w") as f:
    for j, c in enumerate(cases):
        if j in out:
            f.write(json.dumps({**c, "findings": out[j]["findings"], "options": out[j]["options"], "findings_en": c["findings"], "options_en": c["options"]}, ensure_ascii=False) + "\n")
print("translated", len(out), "of", len(cases), "failed:", [cases[j]["case_id"] for j in range(len(cases)) if j not in out])
