"""EXTRA: choose the answer prefix for the format-free analysis by ONE criterion, fixed beforehand:
the highest probability mass on the letters ' A'/' B'/' C' at the next-token position for the pretrained model.
Uses 30 TRAINING cases only; the held-out set is not touched."""
import unsloth  # noqa: F401
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import cod_common as C
train, _, _ = C.load_splits(); cases = train[:30]
model, tok = C.load_model()
from unsloth import FastLanguageModel
FastLanguageModel.for_inference(model); model.eval()
base = [C.render_prompt(tok, c) for c in cases]
ids = [tok.encode(" " + L, add_special_tokens=False)[0] for L in C.LETTERS]
out = {"criterion": "highest mean probability mass on ' A'/' B'/' C' (pretrained model, 30 training cases)", "prefixes": {}}
for pre in ["The most likely diagnosis is option", "The most likely diagnosis is", "Answer:", "The answer is", "The correct option is", "Option"]:
    enc = tok([p + pre for p in base], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        pr = torch.softmax(model(**enc).logits[:, -1, :].float(), -1)
    top = torch.topk(pr.mean(0), 3)
    out["prefixes"][pre] = {"letter_mass": float(pr[:, ids].sum(1).mean()), "top_next_tokens": [[tok.decode([i]), round(v, 3)] for v, i in zip(top.values.tolist(), top.indices.tolist())]}
out["chosen"] = max(out["prefixes"], key=lambda k: out["prefixes"][k]["letter_mass"])
json.dump(out, open(ROOT / "results" / "extra" / "prefix_probe.json", "w"), indent=1)
print("CHOSEN", out["chosen"], {k: round(v["letter_mass"], 2) for k, v in out["prefixes"].items()})
