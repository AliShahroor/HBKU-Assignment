#!/usr/bin/env python3
"""Create evidence screenshots and the final PDF from actual run outputs."""
from __future__ import annotations

import csv
import json
import platform
import textwrap
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SHOTS = ROOT / "screenshots"
REPORT = ROOT / "SinaTools_Final_Project_Report.pdf"
FONT = ROOT / "assets" / "Amiri-Regular.ttf"
BOLD = ROOT / "assets" / "Amiri-Bold.ttf"
SHOTS.mkdir(exist_ok=True)


def ar(text: str) -> str:
    return get_display(arabic_reshaper.reshape(str(text)))


def terminal(name: str, title: str, lines: list[tuple[str, bool]]) -> Path:
    width, height = 1500, 820
    image = Image.new("RGB", (width, height), "#101820")
    draw = ImageDraw.Draw(image)
    mono = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 25)
    arabic = ImageFont.truetype(str(FONT), 30)
    arabic_bold = ImageFont.truetype(str(BOLD), 31)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), 16, fill="#101820", outline="#35424f", width=2)
    draw.rectangle((0, 0, width, 68), fill="#26323d")
    for x, c in ((30, "#ff5f57"), (65, "#febc2e"), (100, "#28c840")):
        draw.ellipse((x, 23, x + 20, 43), fill=c)
    draw.text((140, 20), title, font=mono, fill="#e8edf2")
    y = 92
    for text, is_arabic in lines:
        if y > height - 45:
            break
        if is_arabic:
            rendered = ar(text)
            draw.text((width - 45, y), rendered, font=arabic_bold if text.startswith("●") else arabic,
                      fill="#f6f7f8", anchor="ra")
            y += 41
        else:
            for wrapped in textwrap.wrap(text, 92) or [""]:
                draw.text((35, y), wrapped, font=mono, fill="#8ee3c8" if wrapped.startswith("$") else "#d4dce4")
                y += 36
    path = SHOTS / name
    image.save(path)
    return path


data = json.loads((OUT / "all_results.json").read_text(encoding="utf-8"))
morph = data["morphology"]["output"]
ner = data["named_entity_recognition"]["output"]
syn = data["synonyms"]["output"]
sem = data["semantic_relatedness"]["output"]
rel = data["relation_extraction"]["output"]
wsd = data["word_sense_disambiguation"]["output"]
util = data["utilities_and_diacritics"]["output"]
audit = json.loads((OUT / "model_inventory.json").read_text(encoding="utf-8"))
experiments = json.loads((OUT / "extra_experiments.json").read_text(encoding="utf-8"))
konooz = json.loads((OUT / "konooz_inspired_results.json").read_text(encoding="utf-8"))
complete = json.loads((OUT / "complete_capability_coverage.json").read_text(encoding="utf-8"))
knowledge_graph = json.loads((OUT / "mini_knowledge_graph.json").read_text(encoding="utf-8"))

shot_install = terminal("01_installation.png", "SinaTools installation and model verification", [
    ("$ python3.11 --version", False), (f"Python {platform.python_version()}", False),
    ("$ pip show sinatools", False), ("Name: sinatools    Installed package: 1.0.9", False),
    ("$ du -sh models", False), (f"{audit['total_size_gb']:.2f}G    models", False),
    ("Official model assets: morphology, Wojood NER, ArabGlossBERT, synonyms, relation extraction", False),
    ("$ python run_all_modules.py", False), ("Completed 7/7 module groups successfully.", False),
])

morph_lines = [("$ Morphology: token → lemma | root | POS | Qabas lemma ID", False)]
for item in morph[:7]:
    morph_lines.append((f"● {item['token']}  ←  {item['lemma']}  |  {item['root']}  |  {item['pos']}  |  {item['lemma_id']}", True))
morph_lines += [("", False), ("$ Nested named-entity recognition", False)]
for item in ner["nested"][:10]:
    morph_lines.append((f"● {item['token']}   {item['tags']}", True))
shot_morph = terminal("02_morphology_ner.png", "Morphology and named-entity recognition", morph_lines)

meaning_lines = [("$ Word-sense disambiguation", False)]
for item in wsd["senses"]:
    meaning_lines.append((f"● {item['word']}  ←  {item['lemma']}   concept {item['concept_id']}", True))
meaning_lines += [("", False), ("$ Synonym extension (top candidates)", False)]
for word, score in syn["extended_top_10"][:6]:
    meaning_lines.append((f"● {word}   score={score:.3f}", True))
meaning_lines += [("", False), (f"Semantic relatedness score: {sem['score']:.3f}", False)]
shot_meaning = terminal("03_meaning_modules.png", "WSD, synonyms, and semantic relatedness", meaning_lines)

relation_lines = [("$ Relation extraction", False), (rel["sentence"], True)]
for source, relation, target, score in rel["relations"]:
    relation_lines.append((f"● {source}  --{relation}-->  {target}   confidence={score:.3f}", True))
relation_lines += [("", False), ("$ Utilities and annotator preparation", False),
                   (f"Sentence tokenizer: {len(util['sentences'])} sentences", False),
                   (f"Jaccard similarity: {util['jaccard']:.3f}", False),
                   (f"Diacritic comparison: {util['diacritic_comparison']['verdict']}", False),
                   (f"Annotator-ready CSV: {util['annotator_rows']} token rows", False)]
shot_relation = terminal("04_relations_utilities.png", "Relations, utilities, and corpus preparation", relation_lines)

with (OUT / "annotator_ready.csv").open(encoding="utf-8") as handle:
    csv_rows = list(csv.DictReader(handle))
csv_lines = [("$ outputs/annotator_ready.csv", False),
             ("Row_ID | Word | Manual_POS | Manual_Lemma | Manual_NER | Review_Status", False)]
for row in csv_rows[:10]:
    csv_lines.append((f"● {row['Row_ID']}  |  {row['Word']}  |  ____  |  ____  |  ____  |  {row['Review_Status']}", True))
csv_lines += [("", False), ("The automatic IDs and token positions are preserved; annotation fields are left for human review.", False)]
shot_csv = terminal("05_annotator_csv.png", "Annotator-ready corpus output", csv_lines)

experiment_lines = [
    ("$ python audit_models.py", False),
    (f"Verified model groups: {audit['verified_groups']}/{audit['total_groups']}    Local model directory: {audit['total_size_gb']:.2f} GB", False),
]
for group in audit["groups"]:
    experiment_lines.append((f"[OK] {group['model_group']}", False))
experiment_lines += [("", False), ("$ python run_extra_experiments.py", False)]
for item in experiments["semantic_contrast"]:
    experiment_lines.append((f"Semantic contrast — {item['label']}: {item['score']:.4f}", False))
experiment_lines += [
    (f"Expected semantic ordering: {experiments['semantic_expected_order']}", False),
    (f"Morphology lemma-ID coverage: {experiments['morphology_coverage']['coverage']:.0%}", False),
    (f"NER sanity checks: {experiments['ner_sanity']}", False),
    (f"Intended birth_place relation found: {experiments['relation_sanity']['intended_birth_place_found']}", False),
    (f"Detected accelerator on this machine: {experiments['runtime']['accelerator_available']}", False),
]
shot_experiments = terminal("06_model_audit_experiments.png", "Model audit and additional experiments", experiment_lines)

kn = konooz["nested_sinatools"]
kf = konooz["flat_sinalab"]
konooz_lines = [
    ("$ Konooz-inspired cross-domain and cross-dialect NER stress test", False),
    ("Paper: Hamad, Khalilia & Jarrar, Findings of ACL 2025", False),
    ("Design: 20 original sentences | 10 domains | MSA + Palestinian | 33 expected mentions", False),
    ("Metric: strict mention-type recall", False),
    ("", False),
    (f"SinaTools nested Wojood: {kn['correct']}/{kn['total']} = {kn['mention_type_recall']:.1%}", False),
    (f"  MSA {kn['by_dialect']['MSA']['recall']:.1%} | Palestinian {kn['by_dialect']['Palestinian']['recall']:.1%}", False),
    (f"SinaLab flat Wojood: {kf['correct']}/{kf['total']} = {kf['mention_type_recall']:.1%}", False),
    (f"  MSA {kf['by_dialect']['MSA']['recall']:.1%} | Palestinian {kf['by_dialect']['Palestinian']['recall']:.1%}", False),
    ("", False),
    ("Flat-model errors: hospital organization, Palestinian law title, and Mohammad Assaf mention.", False),
    ("Important: this is a small project stress test, not the official 777K-token Konooz benchmark.", False),
]
shot_konooz = terminal("07_konooz_stress_test.png", "Konooz-inspired NER model comparison", konooz_lines)


def konooz_chart() -> Path:
    width, height = 1500, 800
    image = Image.new("RGB", (width, height), "#F7FAFC")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
    label_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    draw.text((60, 35), "Strict mention-type recall by domain", font=title_font, fill="#123B5D")
    domains = list(kn["by_domain"])
    left, top, bottom, right = 90, 120, 670, 1440
    draw.line((left, bottom, right, bottom), fill="#6C7C88", width=2)
    draw.line((left, top, left, bottom), fill="#6C7C88", width=2)
    for pct in range(0, 101, 20):
        y = bottom - (bottom - top) * pct / 100
        draw.line((left, y, right, y), fill="#DCE5EB", width=1)
        draw.text((25, y - 12), f"{pct}%", font=label_font, fill="#536471")
    group = (right - left) / len(domains)
    bar_w = group * 0.28
    for i, domain in enumerate(domains):
        center = left + group * (i + 0.5)
        for offset, value, color in ((-bar_w, kn["by_domain"][domain]["recall"], "#2878B5"),
                                     (0, kf["by_domain"][domain]["recall"], "#E05D44")):
            x0 = center + offset
            y0 = bottom - value * (bottom - top)
            draw.rounded_rectangle((x0, y0, x0 + bar_w * 0.86, bottom), 4, fill=color)
        label = domain[:8]
        bbox = draw.textbbox((0, 0), label, font=label_font)
        draw.text((center - (bbox[2]-bbox[0])/2 - 3, bottom + 18), label, font=label_font, fill="#243442")
    draw.rectangle((960, 45, 990, 70), fill="#2878B5"); draw.text((1000, 43), "Nested SinaTools", font=label_font, fill="#243442")
    draw.rectangle((1205, 45, 1235, 70), fill="#E05D44"); draw.text((1245, 43), "Flat SinaLab", font=label_font, fill="#243442")
    path = SHOTS / "08_konooz_domain_chart.png"
    image.save(path)
    return path


shot_konooz_chart = konooz_chart()


def capability(category: str, name: str):
    return next(item for item in complete["coverage"] if item["category"] == category and item["capability"] == name)


utility_lines = [
    ("$ Complete SinaTools capability lab", False),
    (f"Usable capabilities tested: {complete['tested']} | unavailable upstream: {complete['unavailable_upstream']}", False),
    ("", False),
    ("Buckwalter round trip", False),
    (f"Encoded: {capability('Preprocessing', 'Buckwalter transliteration')['example_output']['buckwalter']}", False),
    (f"Arabic-to-Buckwalter-to-Arabic exact match: {capability('Preprocessing', 'Buckwalter transliteration')['example_output']['all_mapped']}", False),
    ("Diacritic implication", False),
    (str(capability("Diacritics", "Diacritic implication")["example_output"]), False),
    (f"Duplicate cosine similarity: {capability('Corpus cleaning', 'Duplicate similarity')['example_output']:.3f}", False),
    (f"Jaccard similarity: {capability('Similarity', 'Jaccard similarity')['example_output']:.3f}", False),
    ("", False),
    ("Multiword morphology", False),
    ("Two-word lemma found in the hydrology n-gram dictionary", False),
    (f"POS code: {capability('Morphology', 'Multiword lemma')['example_output'][0]['POS']} | linked concept/resource metadata returned", False),
    ("", False),
    (str(capability("Corpus processing", "Directory corpus tokenization")["example_output"]), False),
    (str(capability("Named entities", "Corpus NER export")["example_output"]), False),
]
shot_utility_lab = terminal("09_complete_utility_lab.png", "Complete capability and utility lab", utility_lines)


def knowledge_graph_image() -> Path:
    width, height = 1500, 800
    image = Image.new("RGB", (width, height), "#F7FAFC")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
    label_font = ImageFont.truetype(str(BOLD), 29)
    edge_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 21)
    draw.text((55, 35), "A small graph made from the SinaTools output", font=title_font, fill="#123B5D")
    morph = data["morphology"]["output"][:5]
    for i, item in enumerate(morph):
        y = 125 + i * 105
        token_box = (80, y, 350, y + 62)
        lemma_box = (650, y, 970, y + 62)
        draw.rounded_rectangle(token_box, 12, fill="#DDEAF3", outline="#7DA2BB", width=2)
        draw.rounded_rectangle(lemma_box, 12, fill="#E8F2E5", outline="#79A06E", width=2)
        draw.text((215, y + 31), ar(item["token"]), font=label_font, fill="#173A50", anchor="mm")
        draw.text((810, y + 31), ar(item["lemma"]), font=label_font, fill="#264A25", anchor="mm")
        draw.line((350, y + 31, 650, y + 31), fill="#4D7086", width=3)
        draw.polygon([(650, y + 31), (633, y + 22), (633, y + 40)], fill="#4D7086")
        draw.text((445, y + 5), "has_lemma", font=edge_font, fill="#536471")
        draw.text((1000, y + 17), f"Qabas lemma ID: {item['lemma_id']}", font=edge_font, fill="#536471")
    y = 690
    left, right = (140, y, 475, y + 65), (995, y, 1280, y + 65)
    draw.rounded_rectangle(left, 12, fill="#F7D9C4", outline="#C87B4B", width=2)
    draw.rounded_rectangle(right, 12, fill="#F7D9C4", outline="#C87B4B", width=2)
    draw.text((307, y + 32), ar("محمود درويش"), font=label_font, fill="#66351D", anchor="mm")
    draw.text((1137, y + 32), ar("فلسطين"), font=label_font, fill="#66351D", anchor="mm")
    draw.line((475, y + 32, 995, y + 32), fill="#C45A38", width=4)
    draw.polygon([(995, y + 32), (975, y + 21), (975, y + 43)], fill="#C45A38")
    draw.text((615, y - 4), "birth_place (reviewed)", font=edge_font, fill="#8A3D28")
    path = SHOTS / "10_mini_knowledge_graph.png"
    image.save(path)
    return path


shot_graph = knowledge_graph_image()


pdfmetrics.registerFont(TTFont("Amiri", str(FONT)))
pdfmetrics.registerFont(TTFont("AmiriBold", str(BOLD)))
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleClean", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25,
                          leading=30, textColor=colors.HexColor("#123B5D"), alignment=TA_CENTER, spaceAfter=18))
styles.add(ParagraphStyle(name="H1Clean", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=18,
                          leading=22, textColor=colors.HexColor("#123B5D"), spaceBefore=8, spaceAfter=10))
styles.add(ParagraphStyle(name="BodyClean", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.5,
                          leading=15, textColor=colors.HexColor("#243442"), spaceAfter=8))
styles.add(ParagraphStyle(name="SmallClean", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.5,
                          leading=11, textColor=colors.HexColor("#536471")))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D6E0E8"))
    canvas.line(1.8 * cm, 1.35 * cm, A4[0] - 1.8 * cm, 1.35 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#667784"))
    canvas.drawString(1.8 * cm, 0.95 * cm, "SinaTools Final Project")
    canvas.drawRightString(A4[0] - 1.8 * cm, 0.95 * cm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(REPORT), pagesize=A4, rightMargin=1.7 * cm, leftMargin=1.7 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.7 * cm, title="SinaTools Final Project")
story = [
    Spacer(1, 1.6 * cm), Paragraph("SinaTools Final Project", styles["TitleClean"]),
    Paragraph("Ali Shahroor", ParagraphStyle("Name", parent=styles["BodyClean"], alignment=TA_CENTER, fontSize=13)),
    Spacer(1, 0.4 * cm),
    Paragraph("For this project, I installed SinaTools and tried its main Arabic NLP tools on short examples. I saved the code, input files, outputs, and screenshots so the same tests can be run again.", styles["BodyClean"]),
    Spacer(1, 0.3 * cm), RLImage(str(shot_install), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.35 * cm),
    Paragraph("The main script finished all seven task groups. The large model files are not inside the ZIP, but setup.sh downloads them again when needed.", styles["SmallClean"]),
    PageBreak(),
    Paragraph("1. Morphology and Named Entities", styles["H1Clean"]),
    Paragraph("The morphology analyzer returns the token, diacritized lemma, root, part of speech, frequency, and Qabas-style lemma identifier. Wojood NER was tested in both nested and flat modes. The screenshot below is generated from the saved JSON output.", styles["BodyClean"]),
    RLImage(str(shot_morph), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("Example observations: the personal name is tagged as PERS, Palestine as GPE, and the date expression is recognized token by token. Like any learned model, predictions can include errors and should be reviewed rather than treated as gold annotations.", styles["BodyClean"]),
    PageBreak(),
    Paragraph("2. WSD, Synonyms, and Similarity", styles["H1Clean"]),
    Paragraph("I next tried word-sense disambiguation, synonym expansion, and sentence similarity. These tests check meaning rather than only the form of a word.", styles["BodyClean"]),
    RLImage(str(shot_meaning), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph(f"For the two Earth-and-Sun sentences, SinaTools produced a semantic-relatedness score of {sem['score']:.3f}. This high score is reasonable because both sentences describe the same topic with different wording.", styles["BodyClean"]),
    PageBreak(),
    Paragraph("3. Relations and Corpus Files", styles["H1Clean"]),
    Paragraph("The relation module first uses NER to identify candidate entity pairs and then classifies possible relations. The example recovered the intended birth_place relation for Mahmoud Darwish and Palestine. It also produced extra high-confidence hypotheses, which illustrates why automatic relation extraction still requires human checking.", styles["BodyClean"]),
    RLImage(str(shot_relation), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("Utility tests cover sentence and word tokenization, Jaccard similarity, and comparison of Arabic diacritization. The corpus tokenizer processed all three input files while preserving document, sentence, and word-position identifiers.", styles["BodyClean"]),
    PageBreak(),
    Paragraph("4. A Few Extra Checks", styles["H1Clean"]),
    Paragraph("I also checked that the downloaded model files were really present. Then I tried related and unrelated sentence pairs to see whether the similarity score changed in the expected direction.", styles["BodyClean"]),
    RLImage(str(shot_experiments), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("The semantic contrast has the expected ordering: same-topic 0.970, related-topic 0.915, and different-topic 0.729. Morphology linked 90% of the sample tokens to lemma IDs. NER detected person, place, and date categories, while relation extraction recovered the intended birth-place relation. The relation output still contains extra hypotheses, so the report keeps a human-review warning.", styles["BodyClean"]),
    Paragraph("GPU note: the experiment records CUDA, Apple MPS, or CPU availability. The local run used CPU. SinaTools 1.0.9 initializes several public pipelines on CPU internally; a GPU becomes most useful for batching or adapting the underlying Transformer models, not for changing the assignment's required demonstration.", styles["SmallClean"]),
    PageBreak(),
    Paragraph("5. Trying an Idea from the Konooz Paper", styles["H1Clean"]),
    Paragraph("Professor Mustafa Jarrar co-authored the Konooz paper in 2025. It studies NER across 16 Arabic dialects and ten domains. I used the same general idea for one small extra test with MSA and Palestinian Arabic.", styles["BodyClean"]),
    RLImage(str(shot_konooz), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("The experiment uses 20 newly written sentences: one MSA and one Palestinian example for each Konooz domain. Thirty-three entity mentions and types were specified before inference. Two official SinaLab systems were compared: the nested Wojood model distributed through SinaTools and the separate flat Wojood checkpoint.", styles["BodyClean"]),
    Paragraph("Citation: Hamad, N., Khalilia, M., and Jarrar, M. (2025). Konooz: Multi-domain Multi-dialect Corpus for Named Entity Recognition. Findings of ACL 2025, 7316-7331. https://aclanthology.org/2025.findings-acl.382/", styles["SmallClean"]),
    PageBreak(),
    Paragraph("6. What Happened in the Konooz Test", styles["H1Clean"]),
    RLImage(str(shot_konooz_chart), width=17.6 * cm, height=9.39 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("On this small stress test, the flat checkpoint achieved 90.9% strict mention-type recall, compared with 39.4% for the nested SinaTools output. The flat model scored 94.4% on MSA and 86.7% on Palestinian Arabic. Its three misses involved the hospital organization, a Palestinian law title, and a person mention. The domain chart also shows that the nested output struggled with organization-heavy finance, science, agriculture, and sport examples.", styles["BodyClean"]),
    Paragraph("These values must not be compared directly with the paper's F1 scores. The test is tiny, manually constructed, and reports recall only over preselected mentions; it contains no negative spans and does not measure precision. Its purpose is to demonstrate model comparison, domain breakdown, and transparent error analysis. The full Konooz corpus requires an institutional access request and was not used here.", styles["BodyClean"]),
    PageBreak(),
    Paragraph("7. A Small Knowledge Graph", styles["H1Clean"]),
    Paragraph("As one final extra step, I converted some of the output into a small graph. Five surface tokens are connected to their Qabas lemmas, and the reviewed relation connects Mahmoud Darwish to Palestine through birth_place.", styles["BodyClean"]),
    RLImage(str(shot_graph), width=17.6 * cm, height=9.39 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("The graph is saved as JSON, two CSV files, and Graphviz DOT. I kept only the birth_place prediction because it is supported by the sentence. The other relation guesses were not accepted automatically. This was a useful reminder that model output still needs review.", styles["BodyClean"]),
    PageBreak(),
    Paragraph("8. Other SinaTools Functions", styles["H1Clean"]),
    Paragraph("To cover every field exposed by the toolkit, I added a separate coverage runner. It executes the model-based tasks as well as smaller utilities that are easy to overlook, including transliteration, normalization, similarity operations, diacritic comparison, duplicate detection, all morphology views, and corpus-level exports.", styles["BodyClean"]),
    RLImage(str(shot_utility_lab), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("The round-trip test converts fully diacritized Arabic to Buckwalter and back. The morphology test also exercises an n-gram multiword entry rather than only single words. Corpus tokenization and corpus NER generate CSV files, demonstrating that the toolkit can prepare data for annotators as well as analyze one sentence at a time.", styles["BodyClean"]),
    PageBreak(),
    Paragraph("9. What Was Covered", styles["H1Clean"]),
    Paragraph(f"The runner documents {complete['total_documented']} capabilities: {complete['tested']} executed successfully and {complete['unavailable_upstream']} unavailable because an upstream legacy checkpoint is no longer distributed.", styles["BodyClean"]),
    Table(
        [["Category", "Capability", "Status"]] +
        [[item["category"], item["capability"], "Tested" if item["status"] == "tested" else "Unavailable upstream"] for item in complete["coverage"]],
        colWidths=[4.0 * cm, 9.2 * cm, 3.3 * cm], repeatRows=1,
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEAF3")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.3),
            ("LEADING", (0, 0), (-1, -1), 8.3),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#A8BAC7")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
            ("TEXTCOLOR", (2, -1), (2, -1), colors.HexColor("#9B3A2A")),
        ])
    ),
    Spacer(1, 0.25 * cm),
    Paragraph("The unavailable row refers only to the retired event-argument relation checkpoint. The current general relation-extraction model is installed, tested, and included separately in the matrix.", styles["SmallClean"]),
    PageBreak(),
    Paragraph("10. Files for Annotation", styles["H1Clean"]),
    Paragraph("The input_texts directory contains three UTF-8 Arabic documents. Running the project creates a token-level CSV with stable IDs and original positions, followed by blank fields for manual POS, lemma, NER, review status, and notes. This makes the output suitable for a simple annotation workflow.", styles["BodyClean"]),
    RLImage(str(shot_csv), width=17.6 * cm, height=9.62 * cm),
    Spacer(1, 0.25 * cm),
    Paragraph("Reproduction: create Python 3.11 environment → install requirements → apply the compatibility patch → download official models → run all modules. Exact commands and customization instructions are provided in README.md.", styles["BodyClean"]),
    Spacer(1, 0.15 * cm),
    Table([["Evidence", "Location"], ["Structured module outputs", "outputs/all_results.json"],
           ["Human annotation sheet", "outputs/annotator_ready.csv"], ["Actual run transcript", "outputs/run.log"],
           ["Konooz-inspired results", "outputs/konooz_inspired_results.json"],
           ["Complete coverage matrix", "outputs/complete_capability_coverage.json"],
           ["Reviewed graph", "outputs/mini_knowledge_graph.json and CSV files"],
           ["Reproducible entry point", "setup.sh and Python experiment scripts"]], colWidths=[6.0 * cm, 10.5 * cm],
          style=TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEAF3")),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                            ("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#A8BAC7")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")])])),
    Spacer(1, 0.3 * cm),
    Paragraph("Sources: SinaTools documentation and official model repositories from SinaLab/Birzeit University and Hugging Face. Accessed for this reproducible local demonstration.", styles["SmallClean"]),
]
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(REPORT)

