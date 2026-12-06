#!/usr/bin/env python3
"""Generate a shorter, plain student-style version of the final report."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SHOTS = ROOT / "screenshots"
PDF = ROOT / "SinaTools_Final_Project_Report.pdf"
REPO_URL = "https://github.com/AliShahroor/HBKU-Assignment/tree/main/SinaTools-Final-Project"

main = json.loads((OUT / "all_results.json").read_text(encoding="utf-8"))
extra = json.loads((OUT / "extra_experiments.json").read_text(encoding="utf-8"))
konooz = json.loads((OUT / "konooz_inspired_results.json").read_text(encoding="utf-8"))
coverage = json.loads((OUT / "complete_capability_coverage.json").read_text(encoding="utf-8"))

styles = getSampleStyleSheet()
title = ParagraphStyle("StudentTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22,
                       leading=26, alignment=TA_CENTER, textColor=colors.black, spaceAfter=10)
h1 = ParagraphStyle("StudentH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16,
                    leading=20, textColor=colors.black, spaceAfter=8)
body = ParagraphStyle("StudentBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.5,
                      leading=15, textColor=colors.black, spaceAfter=8)
small = ParagraphStyle("StudentSmall", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#444444"))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(1.7 * cm, 0.9 * cm, "SinaTools Final Project")
    canvas.drawRightString(A4[0] - 1.7 * cm, 0.9 * cm, str(doc.page))
    canvas.restoreState()


def picture(name, height=8.7 * cm):
    return Image(str(SHOTS / name), width=17.5 * cm, height=height)


table_style = TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6E6E6")),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#888888")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
])

story = [
    Paragraph("SinaTools Final Project", title),
    Paragraph("Ali Shahroor", ParagraphStyle("Name", parent=body, alignment=TA_CENTER, fontSize=12)),
    Spacer(1, 0.25 * cm),
    Paragraph("What the assignment asked", h1),
    Paragraph("The main goal was to install SinaTools, download its models, and show that the tools work on Arabic examples. We were asked to try most of the available tasks, especially morphology and POS tagging, named entities, relations, and similar functions. The submission also needs a PDF and the code folder.", body),
    Paragraph("What I did", h1),
    Paragraph("I installed the package in a Python 3.11 environment and downloaded the models into the project folder. I wrote one script that runs the main tasks and saves the results as JSON and CSV. I also kept the input texts and setup commands so the project can be repeated on another computer.", body),
    Paragraph(f'The complete code, Arabic examples, saved outputs, screenshots, and reproduction instructions are available in the <link href="{REPO_URL}" color="#1A5FB4"><u>GitHub project folder</u></link>. The large model files are not stored in the repository; setup.sh downloads them when the project is reproduced.', body),
    picture("01_installation.png", 8.0 * cm),
    Spacer(1, 0.2 * cm),
    Paragraph("The main run finished all seven task groups. The model files are large, so they are downloaded by setup.sh instead of being placed inside the ZIP.", small),

    PageBreak(), Paragraph("Main SinaTools examples", h1),
    Paragraph("I first tested the morphology analyzer. It returned a lemma, Qabas lemma ID, root, POS tag, and frequency for each token. I then tested Wojood NER in nested and flat modes. The output below is taken from the saved run, not typed manually.", body),
    picture("02_morphology_ner.png", 8.7 * cm),
    Paragraph("Some predictions were correct, but there were also questionable tags. I left these visible because the point was to test the model and inspect its output, not to claim that every prediction is correct.", body),
    Table([["Task", "Example result"],
           ["Morphology", "10 tokens analyzed; 9 received a non-zero Qabas lemma ID"],
           ["NER", "Person, location/GPE, and date tags were found"],
           ["Corpus preparation", "68 token rows were written to the annotator CSV"]],
          colWidths=[5.0 * cm, 11.5 * cm], style=table_style),

    PageBreak(), Paragraph("Other models I tried", h1),
    Paragraph("I also ran word-sense disambiguation, synonym expansion, semantic relatedness, and relation extraction. These tests use the larger Transformer and graph models downloaded with the project.", body),
    picture("03_meaning_modules.png", 7.0 * cm),
    Spacer(1, 0.15 * cm),
    picture("04_relations_utilities.png", 7.0 * cm),
    Paragraph("The related Earth-and-Sun sentences received 0.970, while an unrelated cooking sentence received 0.729. The relation tool found the intended birth_place relation, but it also returned extra guesses. I therefore treated relation output as something that needs manual checking.", body),

    PageBreak(), Paragraph("Extra test based on the Konooz paper", h1),
    Paragraph("I wanted one extra experiment connected to the course. Professor Mustafa Jarrar co-authored the 2025 Konooz paper about NER across dialects and domains. I wrote 20 small examples covering the same ten domain names in MSA and Palestinian Arabic. This is only a small class experiment; it is not the official Konooz dataset.", body),
    Image(str(SHOTS / "08_konooz_domain_chart.png"), width=17.5 * cm, height=9.3 * cm),
    Table([["Model", "Overall", "MSA", "Palestinian"],
           ["SinaTools nested Wojood", "39.4%", "38.9%", "40.0%"],
           ["SinaLab flat Wojood", "90.9%", "94.4%", "86.7%"]],
          colWidths=[7.0 * cm, 3.1 * cm, 3.1 * cm, 3.3 * cm], style=table_style),
    Spacer(1, 0.15 * cm),
    Paragraph("The metric is strict mention-type recall over 33 manually selected mentions. It does not measure precision and should not be compared directly with the paper's official F1 results. The test mainly helped me see how model choice and domain can change the output.", small),
    Paragraph("Reference: Hamad, Khalilia, and Jarrar. Konooz: Multi-domain Multi-dialect Corpus for Named Entity Recognition. Findings of ACL 2025.", small),

    PageBreak(), Paragraph("One practical use of the output", h1),
    Paragraph("For one final example, I turned part of the output into a small knowledge graph. The blue boxes are surface tokens, the green boxes are their Qabas lemmas, and the orange boxes show a reviewed relation. Only the supported birth_place prediction was kept; the extra relation guesses were rejected.", body),
    Image(str(SHOTS / "10_mini_knowledge_graph.png"), width=17.5 * cm, height=9.3 * cm),
    Paragraph("The graph is saved in four simple formats: JSON, node CSV, edge CSV, and Graphviz DOT. This is not required by the assignment, but it shows how annotations can be used after running the models.", body),
    Table([["Output", "File"],
           ["Graph data", "outputs/mini_knowledge_graph.json"],
           ["Nodes", "outputs/knowledge_graph_nodes.csv"],
           ["Edges", "outputs/knowledge_graph_edges.csv"],
           ["Graphviz", "outputs/mini_knowledge_graph.dot"]],
          colWidths=[5.0 * cm, 11.5 * cm], style=table_style),

    PageBreak(), Paragraph("Functions covered", h1),
    Paragraph(f"I documented {coverage['total_documented']} capabilities. {coverage['tested']} ran successfully. One old event-relation function could not be run because its model checkpoint is no longer available from the original server.", body),
    Table([["Category", "Function", "Result"]] +
          [[item["category"], item["capability"], "Tested" if item["status"] == "tested" else "Model unavailable"] for item in coverage["coverage"]],
          colWidths=[4.0 * cm, 9.3 * cm, 3.2 * cm], repeatRows=1,
          style=TableStyle(table_style.getCommands() + [("FONTSIZE", (0, 0), (-1, -1), 7.2),
                                                       ("LEADING", (0, 0), (-1, -1), 8.2),
                                                       ("TEXTCOLOR", (2, -1), (2, -1), colors.HexColor("#A03020"))])),
    Spacer(1, 0.2 * cm),
    Paragraph("The current general relation extractor was tested successfully. Only the older event-argument checkpoint is missing upstream.", small),

    PageBreak(), Paragraph("Files and reproduction", h1),
    Paragraph("The code folder can be reproduced with the following commands:", body),
    Table([["Step", "Command"],
           ["1", "chmod +x setup.sh"], ["2", "./setup.sh"],
           ["3", "./.venv/bin/python run_all_modules.py"],
           ["4", "./.venv/bin/python run_complete_coverage.py"],
           ["5", "Run the optional Konooz and graph scripts if needed"]],
          colWidths=[2.0 * cm, 14.5 * cm], style=table_style),
    Spacer(1, 0.4 * cm),
    Paragraph("The generated files include the complete model outputs and an annotator-ready CSV that preserves each token's sentence and word position.", body),
    Table([["File", "Purpose"],
           ["README.md", "Setup and explanation"],
           ["outputs/all_results.json", "Main model outputs"],
           ["outputs/annotator_ready.csv", "Token-level file for annotation"],
           ["outputs/konooz_inspired_results.json", "Small NER comparison"],
           ["outputs/complete_capability_coverage.json", "Full function checklist"]],
          colWidths=[7.2 * cm, 9.3 * cm], style=table_style),
    Spacer(1, 0.3 * cm),
    Paragraph(f'<b>Project repository:</b> <link href="{REPO_URL}" color="#1A5FB4"><u>{REPO_URL}</u></link>', small),
]

doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                        topMargin=1.4 * cm, bottomMargin=1.5 * cm, title="SinaTools Final Project",
                        author="Ali Shahroor")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(PDF)

