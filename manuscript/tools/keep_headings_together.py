#!/usr/bin/env python3
"""Stop a heading or a table caption from being left alone at the foot of a page.

Word keeps a heading with what follows it only when the heading paragraph
carries "keep with next". Two things defeat that here:

  1. Several heading styles in the ITB template (JudulBab, judulBab15,
     Lampiran, Lampiransub1, judulTabel, the judulsubab family) never had the
     property at all.
  2. Every heading in the manuscript is followed by an empty spacer paragraph
     that sets the gap before the body text. The heading is held to the spacer,
     and the spacer is free to sit at the bottom of the page on its own, which
     puts the heading there with it.

This sets the property on those styles and on each spacer that follows a
heading, so a heading always drags the first line of its text along. Headings
also get "keep lines together" so a two-line title cannot be split. Nothing
visible changes: no text, spacing or numbering is touched.

Usage:
    python3 tools/keep_headings_together.py V16-disertasi.docx [-o OUT.docx]
    python3 tools/keep_headings_together.py V16-disertasi.docx --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
w = lambda tag: f"{{{W}}}{tag}"  # noqa: E731

# Heading-like styles that must stay with the text below them.
HEADING_STYLES = {
    "Heading1", "Heading2", "Heading3", "Heading4",
    "JudulBab", "judulBab15", "disertasijudulbab",
    "Lampiran", "Lampiransub1",
    "Judulbabsub1", "JudulBabsub2", "JudulBabSub3",
    "judulsubab", "judulsubabab", "judulsubababab",
}
# A table caption sits above its table and belongs with it.
CAPTION_STYLES = {"judulTabel"}

# Order of the first elements of CT_PPrBase; a property must be inserted in
# schema order or Word rejects the part.
PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr",
             "widowControl", "numPr", "suppressLineNumbers", "pBdr", "shd",
             "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
             "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN",
             "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind",
             "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc"]


def _ensure_prop(ppr, name: str) -> bool:
    """Add <w:NAME/> to a pPr in schema order. True when it was added."""
    if ppr.find(w(name)) is not None:
        return False
    el = etree.SubElement(ppr, w(name))
    ppr.remove(el)
    rank = PPR_ORDER.index(name)
    for i, child in enumerate(ppr):
        tag = etree.QName(child).localname
        if tag not in PPR_ORDER or PPR_ORDER.index(tag) > rank:
            ppr.insert(i, el)
            break
    else:
        ppr.append(el)
    return True


def _para_ppr(p):
    ppr = p.find(w("pPr"))
    if ppr is None:
        ppr = etree.Element(w("pPr"))
        p.insert(0, ppr)
    return ppr


def _style_of(p) -> str:
    ppr = p.find(w("pPr"))
    if ppr is None:
        return ""
    st = ppr.find(w("pStyle"))
    return st.get(w("val")) if st is not None else ""


def _text(p) -> str:
    return "".join(t.text or "" for t in p.iter(w("t"))).strip()


def fix(doc_xml: bytes, styles_xml: bytes):
    """Return (new document.xml, new styles.xml, report)."""
    report = {"styles": [], "spacers": 0, "headings": 0, "captions": 0}

    styles = etree.fromstring(styles_xml)
    for style in styles.iter(w("style")):
        sid = style.get(w("styleId"))
        if sid not in HEADING_STYLES | CAPTION_STYLES:
            continue
        ppr = style.find(w("pPr"))
        if ppr is None:
            ppr = etree.Element(w("pPr"))
            rpr = style.find(w("rPr"))
            style.insert(list(style).index(rpr) if rpr is not None else len(style), ppr)
        added = [n for n in ("keepNext", "keepLines") if _ensure_prop(ppr, n)]
        if added:
            report["styles"].append(f"{sid} (+{', '.join(added)})")

    doc = etree.fromstring(doc_xml)
    body = doc.find(w("body"))
    blocks = list(body)
    for i, block in enumerate(blocks):
        if block.tag != w("p"):
            continue
        style = _style_of(block)
        if style in HEADING_STYLES and _text(block):
            if _ensure_prop(_para_ppr(block), "keepNext"):
                report["headings"] += 1
            # Hold the empty spacers after the heading to the first real
            # paragraph, otherwise the chain ends on a blank line.
            j = i + 1
            while j < len(blocks) and blocks[j].tag == w("p") and not _text(blocks[j]):
                if _ensure_prop(_para_ppr(blocks[j]), "keepNext"):
                    report["spacers"] += 1
                j += 1
        elif style in CAPTION_STYLES and _text(block):
            if _ensure_prop(_para_ppr(block), "keepNext"):
                report["captions"] += 1

    return (etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True),
            etree.tostring(styles, xml_declaration=True, encoding="UTF-8", standalone=True),
            report)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("docx")
    ap.add_argument("-o", "--out", help="default: edit in place")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.docx)
    with zipfile.ZipFile(src) as zf:
        parts = {n: zf.read(n) for n in zf.namelist()}
        infos = zf.infolist()

    new_doc, new_styles, report = fix(parts["word/document.xml"], parts["word/styles.xml"])
    print(f"styles updated : {', '.join(report['styles']) or 'none'}")
    print(f"headings       : {report['headings']} given keep-with-next")
    print(f"spacers        : {report['spacers']} held to the paragraph below")
    print(f"table captions : {report['captions']} held to their table")
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    parts["word/document.xml"] = new_doc
    parts["word/styles.xml"] = new_styles
    out = Path(args.out) if args.out else src
    tmp = out.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for info in infos:  # same part order as the source
            zf.writestr(info.filename, parts[info.filename])
    shutil.move(tmp, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
