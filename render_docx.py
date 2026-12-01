"""Render results/tables.json-style specs to .docx with python-docx (replacement for make_tables_docx.js
when node is not available).

Usage: python render_docx.py results/tables.json outputs/Tables.docx
A spec is {"tables": [item, ...]} where an item is either
  {"title", "columns", "rows", "notes"?, "boldRows"?}  or  {"image", "title", "notes"?}  or
  {"heading": str, "level": int}  or  {"text": str}
"""
import json
import os
import sys

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Inches, Pt


def _font(run, size=9, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def add_par(doc, text, size=11, bold=False, italic=False, space_after=6):
    p = doc.add_paragraph()
    _font(p.add_run(text), size, bold, italic)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def add_table(doc, item):
    add_par(doc, item["title"], size=10, bold=True, space_after=3)
    cols, rows = item["columns"], item["rows"]
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Table Grid"
    for cell, c in zip(t.rows[0].cells, cols):
        cell.text = ""
        _font(cell.paragraphs[0].add_run(str(c)), 8, bold=True)
    bold_rows = set(item.get("boldRows", []))
    for i, r in enumerate(rows):
        cells = t.add_row().cells
        for cell, v in zip(cells, r):
            cell.text = ""
            _font(cell.paragraphs[0].add_run("" if v is None else str(v)), 8, bold=i in bold_rows)
    for n in item.get("notes", []):
        add_par(doc, n, size=8, space_after=2)
    add_par(doc, "", size=6)


def render(spec, out, landscape=True):
    doc = Document()
    sec = doc.sections[0]
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Inches(0.8))
    for item in spec["tables"]:
        if "heading" in item:
            add_par(doc, item["heading"], size=14 if item.get("level", 1) == 1 else 12, bold=True)
        elif "text" in item:
            add_par(doc, item["text"], size=11)
        elif "image" in item:
            if os.path.exists(item["image"]):
                doc.add_picture(item["image"], width=Inches(8.5 if landscape else 6.3))
            else:
                add_par(doc, f"[missing image: {item['image']}]", italic=True)
            add_par(doc, item["title"], size=10, bold=True, space_after=2)
            for n in item.get("notes", []):
                add_par(doc, n, size=8)
        else:
            add_table(doc, item)
    doc.save(out)


if __name__ == "__main__":
    render(json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2])
    print("wrote", sys.argv[2])
