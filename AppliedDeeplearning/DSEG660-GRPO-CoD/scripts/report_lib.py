"""Tiny report renderer: one list of blocks -> REPORT.md and REPORT.pdf (reportlab, pure Python).

Blocks: ("title", text) ("h", text) ("p", text) ("bullets", [text]) ("table", header, rows, caption, col_widths_cm)
        ("image", path, width_cm, caption) ("code", text)
Inline markup in text: **bold**, `code`.
"""
import re
from pathlib import Path


def to_markdown(blocks):
    out = []
    for b in blocks:
        kind = b[0]
        if kind == "title":
            out += [f"# {b[1]}", ""]
        elif kind == "h":
            out += [f"## {b[1]}", ""]
        elif kind == "p":
            out += [b[1], ""]
        elif kind == "bullets":
            out += [f"- {t}" for t in b[1]] + [""]
        elif kind == "table":
            _, header, rows, caption, _w = b
            if caption:
                out += [f"**{caption}**", ""]
            out += ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
            out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows] + [""]
        elif kind == "image":
            _, path, _w, caption = b
            out += [f"![{caption}]({path})", "", f"*{caption}*", ""]
        elif kind == "code":
            out += ["```text", b[1], "```", ""]
    return "\n".join(out)


_ASCII = {"\u2192": "->", "\u2265": ">=", "\u2264": "<=", "\u2212": "-", "\u2248": "~", "\u00d7": "x", "\u00b1": "+/-",
          "\u2013": "-", "\u2014": " - ", "\u201c": '"', "\u201d": '"', "\u2019": "'", "\u00b7": ".", "\u2022": "-"}


def _inline(text):
    for k, v in _ASCII.items():
        text = text.replace(k, v)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+?)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Courier" size="8.5">\1</font>', text)
    return text


def to_pdf(blocks, path, base_dir):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, Paragraph, Preformatted,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13, alignment=TA_LEFT, spaceAfter=5)
    h = ParagraphStyle("h", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=15, spaceBefore=10, spaceAfter=5,
                       textColor=colors.HexColor("#14325c"))
    title = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=17, leading=21, alignment=TA_LEFT,
                           textColor=colors.HexColor("#14325c"), spaceAfter=8)
    cap = ParagraphStyle("cap", parent=body, fontSize=8.6, leading=11, textColor=colors.HexColor("#52514e"), spaceAfter=7)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.4, leading=10.4, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
    code = ParagraphStyle("code", fontName="Courier", fontSize=8, leading=10, backColor=colors.HexColor("#f4f4f2"),
                          borderPadding=4, spaceAfter=7, leftIndent=4, rightIndent=4)
    page_w = A4[0] - 4 * cm
    story = []
    pending_heading = None
    for idx, b in enumerate(blocks):
        kind = b[0]
        if kind == "title":
            story.append(Paragraph(_inline(b[1]), title))
        elif kind == "h":
            nxt = blocks[idx + 1] if idx + 1 < len(blocks) else None
            if nxt is not None and nxt[0] == "table" and len(nxt[2]) <= 10:
                pending_heading = Paragraph(_inline(b[1]), h)    # a short table moves to the next page together with its heading
            else:
                story.append(CondPageBreak(4 * cm))              # otherwise never leave a heading alone at the bottom of a page
                story.append(Paragraph(_inline(b[1]), h))
        elif kind == "p":
            story.append(Paragraph(_inline(b[1]), body))
        elif kind == "bullets":
            story.append(ListFlowable([ListItem(Paragraph(_inline(t), body), leftIndent=12) for t in b[1]],
                                      bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8))
        elif kind == "table":
            _, header, rows, caption, widths = b
            data = [[Paragraph(_inline(str(c)), cellb) for c in header]] + [[Paragraph(_inline(str(c)), cell) for c in r] for r in rows]
            cw = [w * cm for w in widths] if widths else None
            if cw and sum(cw) > page_w:
                cw = [w * page_w / sum(cw) for w in cw]
            t = Table(data, colWidths=cw, repeatRows=1)
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3fa")),
                                   ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
            if len(rows) <= 10:                      # short tables stay on one page with their caption (and heading)
                items = [t, Paragraph(_inline(caption), cap)] if caption else [t, Spacer(1, 6)]
                if pending_heading is not None:
                    items.insert(0, pending_heading); pending_heading = None
                story.append(KeepTogether(items))
            else:                                    # long tables may split across pages (the header row repeats)
                story.append(t); story.append(Paragraph(_inline(caption), cap) if caption else Spacer(1, 6))
        elif kind == "image":
            _, p, w_cm, caption = b
            from PIL import Image as PILImage
            full = Path(base_dir) / p
            iw, ih = PILImage.open(full).size
            w = min(w_cm * cm, page_w)
            story.append(KeepTogether([Image(str(full), width=w, height=w * ih / iw), Paragraph(_inline(caption), cap)]))
        elif kind == "code":
            import textwrap
            wrapped = "\n".join(textwrap.fill(l, 96, subsequent_indent="    ", break_long_words=False) if len(l) > 96 else l
                                for l in b[1].split("\n"))
            story.append(Preformatted(wrapped, code))
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="GRPO Lab report", author="Ali Shahroor")
    doc.build(story)
