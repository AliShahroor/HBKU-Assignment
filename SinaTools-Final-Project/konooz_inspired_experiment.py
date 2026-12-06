#!/usr/bin/env python3
"""Small Konooz-inspired NER stress test; this is not the official Konooz benchmark."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["SINATOOLS_DATA_DIR"] = str(ROOT / "models")
os.environ["HF_HOME"] = str(ROOT / "tmp" / "huggingface")
CASES = json.loads((ROOT / "experiments" / "konooz_inspired_cases.json").read_text(encoding="utf-8"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def nested_predictions():
    from sinatools.ner.entity_extractor import extract
    return [{**case, "predictions": extract(case["text"], "nested")} for case in CASES]


def flat_predictions():
    import torch
    from sinatools.ner.data_format import Vocab, get_dataloaders, text2segments
    from sinatools.ner.nn.BertSeqTagger import BertSeqTagger

    config = json.loads((ROOT / "models" / "ArabicWojood-FlatNER" / "config.json").read_text())
    labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    tag_vocab = Vocab(Counter(labels))
    local_bert = str(ROOT / "models" / "bert-base-arabertv2")
    model = torch.nn.DataParallel(BertSeqTagger(local_bert, num_labels=len(labels), dropout=0.1))
    checkpoint = torch.load(ROOT / "models" / "ArabicWojood-FlatNER" / "pytorch_model.bin",
                            map_location="cpu", weights_only=True)
    # Newer Transformers versions no longer persist position_ids as a parameter.
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()
    outputs = []
    for case in CASES:
        dataset, token_vocab = text2segments(case["text"])
        vocabs = namedtuple("Vocabs", ["tags", "tokens"])(tokens=token_vocab, tags=[tag_vocab])
        loader = get_dataloaders((dataset,), vocabs,
            {"fn": "sinatools.ner.data.datasets.DefaultDataset",
             "kwargs": {"max_seq_len": 512, "bert_model": local_bert}},
            batch_size=1, shuffle=(False,))[0]
        subwords, _, tokens, valid_len = next(iter(loader))
        with torch.no_grad():
            pred = model(subwords).argmax(dim=2)[0].tolist()
        token_stoi = token_vocab.get_stoi()
        unk_id = token_stoi["UNK"]
        tagged = []
        for token, label_id in zip(tokens[0][1:valid_len[0]-1], pred[1:valid_len[0]-1]):
            if token_stoi[token.text] != unk_id:
                tagged.append({"token": token.text, "tags": labels[label_id]})
        outputs.append({**case, "predictions": tagged})
    return outputs


def score(model_name: str, records: list[dict]) -> dict:
    details, by_dialect, by_domain = [], defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for record in records:
        predicted = record["predictions"]
        tokens = [item["token"] for item in predicted]
        for phrase, entity_type in record["entities"]:
            expected_tokens = phrase.split()
            correct = False
            for start in range(len(tokens) - len(expected_tokens) + 1):
                if tokens[start:start + len(expected_tokens)] == expected_tokens:
                    tags = [predicted[i]["tags"].split() for i in range(start, start + len(expected_tokens))]
                    correct = all(any(tag.endswith("-" + entity_type) for tag in token_tags) for token_tags in tags)
                    break
            row = {"dialect": record["dialect"], "domain": record["domain"], "phrase": phrase,
                   "expected_type": entity_type, "correct": correct}
            details.append(row)
            by_dialect[record["dialect"]][0] += int(correct); by_dialect[record["dialect"]][1] += 1
            by_domain[record["domain"]][0] += int(correct); by_domain[record["domain"]][1] += 1
    summary = lambda counts: {k: {"correct": v[0], "total": v[1], "recall": round(v[0]/v[1], 3)} for k, v in counts.items()}
    return {"model": model_name, "correct": sum(x["correct"] for x in details), "total": len(details),
            "mention_type_recall": round(sum(x["correct"] for x in details)/len(details), 3),
            "by_dialect": summary(by_dialect), "by_domain": summary(by_domain), "details": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["nested", "flat", "score"])
    args = parser.parse_args()
    if args.mode == "nested":
        result = nested_predictions()
        (OUT / "konooz_nested_predictions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.mode == "flat":
        result = flat_predictions()
        (OUT / "konooz_flat_predictions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        nested = json.loads((OUT / "konooz_nested_predictions.json").read_text())
        flat = json.loads((OUT / "konooz_flat_predictions.json").read_text())
        result = {
            "experiment": "Konooz-inspired mini stress test",
            "disclaimer": "20 instructor-oriented examples created for this project; not the official Konooz corpus or benchmark.",
            "paper": "Hamad, Khalilia, and Jarrar (ACL 2025), Konooz: Multi-domain Multi-dialect Corpus for Named Entity Recognition",
            "nested_sinatools": score("SinaTools Wojood nested NER", nested),
            "flat_sinalab": score("SinaLab Wojood flat NER", flat),
        }
        (OUT / "konooz_inspired_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))

