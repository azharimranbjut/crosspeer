"""Fill the manuscript template with measured results.

The template contains three kinds of placeholders, all highlighted in yellow:

* ``{{KEY}}`` inline values (for example ``{{C18.CP.W}}``), replaced from
  ``results/manuscript_values.json``;
* a paragraph holding only ``{{TABLE:name}}``, replaced by a table built from
  ``results/tables/name.csv``;
* a paragraph holding only ``{{FIG:name}}``, replaced by
  ``results/figures/name.png``.

Highlighted ``[[AUTHOR: ...]]`` notes mark interpretation that must be
written by the authors after reading the results; they are listed, never
filled automatically. Values that are missing stay highlighted in red.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

TOKEN = re.compile(r"\{\{([^{}]+)\}\}")


def _iter_paragraphs(doc):
    for p in doc.paragraphs:
        yield p
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    yield p


def _set_borders(tbl, header_rows: int = 1):
    tbl_pr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, sz in (("top", 12), ("left", 0), ("bottom", 12), ("right", 0), ("insideH", 0), ("insideV", 0)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:color"), "000000")
        borders.append(el)
    # schema order: tblBorders precedes shd, tblLayout, tblCellMar, tblLook, tblCaption and tblDescription
    later = [c for c in tbl_pr if c.tag in {qn(f"w:{t}") for t in
                                            ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription")}]
    if later:
        later[0].addprevious(borders)
    else:
        tbl_pr.append(borders)
    for cell in tbl.rows[header_rows - 1].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:color"), "000000")
        b.append(bottom)
        tc_pr.append(b)


def _row_flag(row, tag: str) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement(f"w:{tag}"))


def _table_from_csv(doc, path: Path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    ncol = len(df.columns)
    tbl = doc.add_table(rows=len(df) + 1, cols=ncol)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, col in enumerate(df.columns):
        cell = tbl.cell(0, j)
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(col))
        run.bold = True
        run.font.size = Pt(8)
        cell.paragraphs[0].paragraph_format.keep_with_next = True
    _row_flag(tbl.rows[0], "tblHeader")     # repeat the header on every page the table spans
    for i, row in enumerate(df.itertuples(index=False), start=1):
        vals = [str(v) for v in row]
        _row_flag(tbl.rows[i], "cantSplit")
        if ncol > 1 and vals[0] and all(v == "" for v in vals[1:]):   # panel label spanning the table
            cell = tbl.cell(i, 0).merge(tbl.cell(i, ncol - 1))
            cell.text = ""
            run = cell.paragraphs[0].add_run(vals[0])
            run.bold = True
            run.font.size = Pt(8)
            cell.paragraphs[0].paragraph_format.keep_with_next = True
            continue
        for j, v in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.text = ""
            run = cell.paragraphs[0].add_run(v)
            run.font.size = Pt(8)
            if j == 0 and v.startswith("CrossPeer"):
                run.bold = True
            if j > 0:
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_borders(tbl)
    return tbl


def _replace_runs(p, values: dict, missing: set) -> None:
    text = "".join(r.text for r in p.runs)
    if "{{" not in text:
        return
    whole = all(TOKEN.search(r.text) or "{{" not in r.text for r in p.runs)
    if not whole:  # a token is split across runs: merge text into the first run
        first = p.runs[0]
        first.text = text
        for r in p.runs[1:]:
            r.text = ""
    for r in p.runs:
        if "{{" not in r.text:
            continue
        ok = True

        def sub(m):
            nonlocal ok
            key = m.group(1).strip()
            if key in values:
                return str(values[key])
            ok = False
            missing.add(key)
            return m.group(0)

        r.text = TOKEN.sub(sub, r.text)
        r.font.highlight_color = None if ok else WD_COLOR_INDEX.RED


def fill(template: str | Path, values_path: str | Path, out: str | Path, results: str | Path = "results") -> dict:
    results = Path(results)
    values = json.loads(Path(values_path).read_text(encoding="utf-8"))
    doc = Document(str(template))
    missing: set = set()
    notes = []
    for p in list(doc.paragraphs):
        t = p.text.strip()
        m = re.fullmatch(r"\{\{TABLE:([\w\-]+)\}\}", t)
        if m:
            csv = results / "tables" / f"{m.group(1)}.csv"
            if csv.exists():
                tbl = _table_from_csv(doc, csv)
                prev = p._p.getprevious()
                if prev is not None and prev.tag == qn("w:p"):
                    from docx.text.paragraph import Paragraph
                    Paragraph(prev, p._parent).paragraph_format.keep_with_next = True   # caption stays with table
                p._p.addnext(tbl._tbl)
                p._p.getparent().remove(p._p)
            else:
                missing.add(f"TABLE:{m.group(1)}")
            continue
        m = re.fullmatch(r"\{\{FIG:([\w\-]+)\}\}", t)
        if m:
            png = results / "figures" / f"{m.group(1)}.png"
            if png.exists():
                for r in p.runs:
                    r.text = ""
                p.add_run().add_picture(str(png), width=Inches(6.3))
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True   # figure stays with its caption
            else:
                missing.add(f"FIG:{m.group(1)}")
            continue
    for p in _iter_paragraphs(doc):
        _replace_runs(p, values, missing)
        if "[[AUTHOR" in p.text:
            notes.append(p.text.strip()[:160])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print(f"Filled manuscript written to {out}")
    if missing:
        print(f"{len(missing)} placeholder(s) without a value (left highlighted in red):")
        for k in sorted(missing):
            print("  ", k)
    if notes:
        print(f"{len(notes)} [[AUTHOR]] note(s) still need text written from the results:")
        for n in notes:
            print("  -", n)
    return {"missing": sorted(missing), "author_notes": notes}
