#!/usr/bin/env python3
"""Report any page whose last line is a heading or a table caption.

A heading alone at the foot of a page, with its text starting on the next one,
is the fault this looks for. It reads a PDF rendering of the manuscript and
compares the last line of every page against the heading and caption text of
the DOCX.

Lines that share a baseline with other text are table rows, not headings, so
they are ignored; a model name repeated in a results table would otherwise
look like a stranded heading.

Render the PDF first:

    soffice --headless --convert-to pdf --outdir build V16-disertasi.docx

then:

    python3 tools/check_page_endings.py build/V16-disertasi.pdf V16-disertasi.docx

LibreOffice paginates close to Word but not identically, so treat a clean run
as evidence that the keep-with-next properties hold, not as a substitute for a
look at the final PDF out of Word.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
import zipfile

import fitz  # PyMuPDF

HEADING_STYLES = {
    "Heading1", "Heading2", "Heading3", "Heading4",
    "JudulBab", "judulBab15", "disertasijudulbab",
    "Lampiran", "Lampiransub1",
    "Judulbabsub1", "JudulBabsub2", "JudulBabSub3",
    "judulsubab", "judulsubabab", "judulsubababab",
    "judulTabel",
}
BASELINE_TOL = 1.5  # points; lines this close share a row
# Headings are numbered by a field, so the rendering carries a number the DOCX
# text does not: "V.1.3 SparseGate-TCN-RUL" against "SparseGate-TCN-RUL".
NUMBER = re.compile(r"^(?:Bab\s+)?(?:[IVXLC]+|[A-G])(?:\.\d+)*\.?\s+")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).replace(" ", " ")).strip()


def headings(docx: str) -> dict[str, str]:
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode()
    found: dict[str, str] = {}
    for para in re.findall(r"<w:p\b.*?</w:p>", xml, re.S):
        style = re.search(r'<w:pStyle w:val="([^"]+)"', para)
        if not style or style.group(1) not in HEADING_STYLES:
            continue
        text = norm("".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", para)))
        if text:
            found.setdefault(text, style.group(1))
    return found


def page_lines(page):
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = norm("".join(s["text"] for s in line["spans"]))
            if text:
                out.append((line["bbox"][3], line["bbox"][0], text))
    out.sort()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("docx")
    args = ap.parse_args()

    heads = headings(args.docx)
    doc = fitz.open(args.pdf)
    hits = []

    for number in range(1, doc.page_count + 1):
        lines = page_lines(doc[number - 1])
        body = [(y, x, t) for y, x, t in lines if not re.fullmatch(r"[ivxlcdm]+|\d+", t)]
        if not body:
            continue
        y, _, last = body[-1]
        if sum(1 for yy, _, _ in body if abs(yy - y) <= BASELINE_TOL) > 1:
            continue  # a table row, not a heading on its own line
        stripped = NUMBER.sub("", last)
        for text, style in heads.items():
            if text in (last, stripped) or (len(stripped) > 12 and text.startswith(stripped)):
                hits.append((number, style, last))
                break

    for number, style, text in hits:
        print(f"page {number:4d}  {style:14s} {text[:90]}")
    print(f"{len(hits)} stranded heading(s) over {doc.page_count} pages")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
