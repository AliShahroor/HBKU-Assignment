"""EXTRA: does the English-trained GRPO adapter transfer to Chinese prompts? Same 240 held-out cases (machine-translated findings and
options, scripts/20), same verifier, greedy 3-token decoding, base model = adapter disabled. The instruction line is Chinese too.
Also a format-free check: argmax over the first-token probabilities of A/B/C.
Usage: python scripts/21_eval_zh.py"""
import unsloth  # noqa: F401
import importlib.util, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C
spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts" / "04_evaluate.py"); ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

def zh_message(case):
    lines = ["临床表现："] + [f"- {f}" for f in case["findings"]] + ["", "选项："]
    lines += [f"{l}. {o}" for l, o in zip(C.LETTERS, case["options"])]
    lines += ["", "最可能的诊断是哪一个？请只回复字母 A、B 或 C。"]
    return "\n".join(lines)

cases = [json.loads(l) for l in open(ROOT / "results" / "extra" / "zh" / "held_out_zh.jsonl")]
model, tok = C.load_model(adapter=ROOT / "adapter")
from unsloth import FastLanguageModel
try: FastLanguageModel.for_inference(model)
except Exception as e: print("for_inference skipped", repr(e)[:100])
model.eval()
prompts = [tok.apply_chat_template([{"role": "user", "content": zh_message(c)}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for c in cases]
res = {"n_cases": len(cases), "note": "machine-translated (Qwen3-14B), spot-checked only"}
for name, ctx in (("base", model.disable_adapter()), ("adapter", None)):
    def go():
        rows = ev.evaluate(model, tok, cases, prompts, 16)
        probs = C.letter_probabilities(model, tok, prompts, 16)
        free = sum(1 for p, c in zip(probs, cases) if max("ABC", key=lambda l: p[l]) == c["answer"])
        return rows, free, sum(p["mass"] for p in probs) / len(probs)
    if ctx is None: rows, free, mass = go()
    else:
        with ctx: rows, free, mass = go()
    res[name] = {**ev.summarise(rows), "format_free_argmax_correct": free, "mean_letter_mass": mass}
    json.dump(rows, open(ROOT / "results" / "extra" / "zh" / f"heldout_zh_{name}.json", "w"), ensure_ascii=False)
    print(name, res[name]["scorable"], res[name]["correct"], free, flush=True)
b = {r["case_id"]: r for r in json.load(open(ROOT / "results" / "extra" / "zh" / "heldout_zh_base.json"))}
a = {r["case_id"]: r for r in json.load(open(ROOT / "results" / "extra" / "zh" / "heldout_zh_adapter.json"))}
res["improved"] = sum(1 for k in a if a[k]["reward"] == 1 and b[k]["reward"] == 0); res["regressed"] = sum(1 for k in a if a[k]["reward"] == 0 and b[k]["reward"] == 1)
res["mcnemar_exact_p"] = ev.mcnemar_exact(res["improved"], res["regressed"])
json.dump(res, open(ROOT / "results" / "extra" / "zh" / "summary_zh.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k not in ("base", "adapter")}, ensure_ascii=False))
