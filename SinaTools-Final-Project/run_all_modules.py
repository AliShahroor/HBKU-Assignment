#!/usr/bin/env python3
"""Run a representative example for the major SinaTools capabilities."""
from __future__ import annotations

import csv
import json
import os
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["SINATOOLS_DATA_DIR"] = str(ROOT / "models")
os.environ["HF_HOME"] = str(ROOT / "tmp" / "huggingface")
os.environ["TRANSFORMERS_CACHE"] = str(ROOT / "tmp" / "huggingface" / "transformers")
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def safe_json(value):
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        if hasattr(value, "__dict__"):
            return value.__dict__
        return str(value)


results = {}


def run(name, function):
    print(f"\n=== {name} ===", flush=True)
    try:
        value = safe_json(function())
        results[name] = {"status": "success", "output": value}
        print(json.dumps(value, ensure_ascii=False, indent=2)[:6000])
    except Exception as exc:
        results[name] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print(results[name]["error"])
        traceback.print_exc(limit=2)


def utilities():
    from sinatools.utils.tokenizer import sentence_tokenizer, corpus_tokenizer
    from sinatools.utils.tokenizers_words import simple_word_tokenize
    from sinatools.utils.similarity import get_jaccard_similarity
    from sinatools.utils.word_compare import Implication
    text = (ROOT / "input_texts" / "university.txt").read_text(encoding="utf-8")
    corpus_tokenizer(str(ROOT / "input_texts"), str(OUT / "annotator_ready.csv"))
    csv_path = OUT / "annotator_ready.csv"
    with csv_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = list(reader.fieldnames or []) + ["Manual_POS", "Manual_Lemma", "Manual_NER", "Review_Status", "Notes"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            row.update({"Manual_POS": "", "Manual_Lemma": "", "Manual_NER": "", "Review_Status": "pending", "Notes": ""})
            writer.writerow(row)
    imp = Implication("عَلَم", "عِلْم")
    return {
        "sentences": sentence_tokenizer(text),
        "tokens": simple_word_tokenize("ذهب محمد إلى جامعة بيرزيت."),
        "jaccard": get_jaccard_similarity(["اللغة", "العربية"], ["اللغة", "العربية", "الحاسوب"], True, True),
        "diacritic_comparison": {"verdict": imp.verdict, "distance": imp.distance, "conflicts": imp.conflicts},
        "annotator_rows": len(rows),
    }


run("utilities_and_diacritics", utilities)


def morphology():
    from sinatools.morphology.morph_analyzer import analyze
    return analyze("زار الباحث محمد جامعة بيرزيت وكتب تقريرا عن اللغة العربية", language="MSA", task="full")


run("morphology", morphology)


def ner():
    from sinatools.ner.entity_extractor import extract
    sentence = "زار الباحث محمد الخطيب جامعة بيرزيت في فلسطين يوم الخامس عشر من مايو"
    return {"sentence": sentence, "nested": extract(sentence, "nested"), "flat": extract(sentence, "flat")}


run("named_entity_recognition", ner)


def synonyms():
    from sinatools.synonyms.synonyms_generator import extend_synonyms, evaluate_synonyms
    synset = "سعيد|فرح"
    return {"input": synset, "extended_top_10": extend_synonyms(synset, 2)[:10], "evaluation": evaluate_synonyms(synset, 2)}


run("synonyms", synonyms)


def semantic():
    from sinatools.semantic_relatedness.compute_relatedness import get_similarity_score
    a = "تدور الأرض حول الشمس بسرعة كبيرة"
    b = "تتحرك الأرض في مدارها حول الشمس"
    return {"sentence_1": a, "sentence_2": b, "score": get_similarity_score(a, b)}


run("semantic_relatedness", semantic)


def relation():
    from sinatools.relations.relation_extractor import relation_extraction
    sentence = "ولد الشاعر محمود درويش في فلسطين"
    return {"sentence": sentence, "relations": relation_extraction(sentence)}


run("relation_extraction", relation)


def wsd():
    from sinatools.wsd.disambiguator import disambiguate
    sentence = "تمشيت بين الجداول والأنهار"
    return {"sentence": sentence, "senses": disambiguate(sentence)}


run("word_sense_disambiguation", wsd)

(OUT / "all_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
success = sum(item["status"] == "success" for item in results.values())
print(f"\nCompleted {success}/{len(results)} module groups successfully.")

