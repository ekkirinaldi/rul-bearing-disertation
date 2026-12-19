#!/usr/bin/env python3
"""Turn the sidang deck (.pptx) into a web presentation.

    python3 tools/pptx2html.py <deck.pptx> [--videos videos.json] [--out ../site]

Each visible slide becomes a 1920x1080 <section> with text, tables, shapes,
connectors and pictures placed at their PowerPoint positions, so the text stays
real text in the deck's own fonts. videos.json inserts an animation slide after
a given deck slide: [{"after": 9, "src": "video/02-impuls-bearing.mp4", "title": "..."}].
"""
import html
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

from lxml import etree

NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
RID = "{%s}id" % NS["r"]
REMBED = "{%s}embed" % NS["r"]
W_PX = 1920


class Deck:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
        pres = self.xml("ppt/presentation.xml")
        sz = pres.find("p:sldSz", NS)
        self.cx, self.cy = int(sz.get("cx")), int(sz.get("cy"))
        self.k = W_PX / self.cx                       # EMU -> px
        rels = self.rels("ppt/presentation.xml")
        self.slides = [rels[s.get(RID)] for s in pres.find("p:sldIdLst", NS)]
        theme = self.xml("ppt/theme/theme1.xml")
        self.theme = {}
        for c in theme.find(".//a:clrScheme", NS):
            v = c.find("a:srgbClr", NS)
            if v is None:
                v = c.find("a:sysClr", NS)
                self.theme[etree.QName(c).localname] = v.get("lastClr")
            else:
                self.theme[etree.QName(c).localname] = v.get("val")

    def xml(self, name):
        return etree.fromstring(self.z.read(name))

    def rels(self, name):
        d, f = name.rsplit("/", 1)
        rp = f"{d}/_rels/{f}.rels"
        out = {}
        if rp in self.z.namelist():
            for r in etree.fromstring(self.z.read(rp)):
                t = r.get("Target")
                out[r.get("Id")] = t if r.get("TargetMode") == "External" else norm(d, t)
        return out


def norm(base, target):
    parts = (base + "/" + target).split("/")
    out = []
    for p in parts:
        if p == "..":
            out.pop()
        elif p and p != ".":
            out.append(p)
    return "/".join(out)


# ------------------------------------------------------------------ colours
class Colours:
    def __init__(self, deck, clrmap):
        self.deck, self.map = deck, clrmap

    def scheme(self, name):
        name = self.map.get(name, name)
        return self.deck.theme.get(name, "000000")

    def of(self, el):
        """colour of a solidFill-like element, as #rrggbb plus alpha (0..1)"""
        if el is None:
            return None
        c = el.find("a:srgbClr", NS)
        hexv = None
        if c is not None:
            hexv = c.get("val")
        else:
            c = el.find("a:schemeClr", NS)
            if c is not None:
                hexv = self.scheme(c.get("val"))
            else:
                c = el.find("a:prstClr", NS)
                if c is not None:
                    hexv = {"black": "000000", "white": "FFFFFF"}.get(c.get("val"), "000000")
        if hexv is None:
            return None
        r, g, b = int(hexv[0:2], 16), int(hexv[2:4], 16), int(hexv[4:6], 16)
        alpha = 1.0
        for m in c:
            tag, v = etree.QName(m).localname, int(m.get("val", "0")) / 100000
            if tag == "alpha":
                alpha = v
            elif tag == "lumMod":
                r, g, b = r * v, g * v, b * v
            elif tag == "lumOff":
                r, g, b = r + 255 * v, g + 255 * v, b + 255 * v
            elif tag == "tint":
                r, g, b = 255 - (255 - r) * v, 255 - (255 - g) * v, 255 - (255 - b) * v
            elif tag == "shade":
                r, g, b = r * v, g * v, b * v
        r, g, b = (max(0, min(255, int(round(x)))) for x in (r, g, b))
        return f"rgba({r},{g},{b},{alpha:.3f})" if alpha < 1 else f"#{r:02x}{g:02x}{b:02x}"


# ------------------------------------------------------------------ text styles
FONT_STACK = {
    "Average": "'Average', Georgia, serif",
    "Source Sans 3": "'Source Sans 3', Arial, sans-serif",
    "Source Serif 4": "'Source Serif 4', Georgia, serif",
    "Oswald": "'Oswald', 'Arial Narrow', sans-serif",
    "Calibri": "Carlito, Calibri, Arial, sans-serif",
    "Times New Roman": "'Times New Roman', Times, serif",
    "Arial": "Arial, Helvetica, sans-serif",
}


def font_css(name):
    return FONT_STACK.get(name, f"'{name}', Arial, sans-serif")


def merge(*dicts):
    out = {}
    for d in dicts:
        if d:
            out.update({k: v for k, v in d.items() if v is not None})
    return out


def rpr_props(el, col):
    """run properties from an rPr / defRPr / endParaRPr element"""
    if el is None:
        return {}
    d = {}
    if el.get("sz"):
        d["sz"] = int(el.get("sz")) / 100
    for k in ("b", "i"):
        if el.get(k) is not None:
            d[k] = el.get(k) in ("1", "true")
    if el.get("u") and el.get("u") != "none":
        d["u"] = True
    if el.get("baseline"):
        d["baseline"] = int(el.get("baseline"))
    if el.get("cap"):
        d["cap"] = el.get("cap")
    f = el.find("a:solidFill", NS)
    if f is not None:
        d["color"] = col.of(f)
    lat = el.find("a:latin", NS)
    if lat is not None and lat.get("typeface") and not lat.get("typeface").startswith("+"):
        d["font"] = lat.get("typeface")
    hl = el.find("a:highlight", NS)
    if hl is not None:
        d["hl"] = col.of(hl)
    return d


def ppr_props(el, col):
    if el is None:
        return {}
    d = {}
    for k in ("algn", "marL", "indent"):
        if el.get(k) is not None:
            d[k] = el.get(k)
    ls = el.find("a:lnSpc/a:spcPct", NS)
    if ls is not None:
        d["lnSpc"] = int(ls.get("val")) / 100000
    for tag in ("spcBef", "spcAft"):
        e = el.find(f"a:{tag}/a:spcPts", NS)
        if e is not None:
            d[tag] = int(e.get("val")) / 100
    if el.find("a:buNone", NS) is not None:
        d["bu"] = None
    bc = el.find("a:buChar", NS)
    if bc is not None:
        d["bu"] = bc.get("char")
    ba = el.find("a:buAutoNum", NS)
    if ba is not None:
        d["bu"] = "#auto"
    bclr = el.find("a:buClr", NS)
    if bclr is not None:
        d["buClr"] = col.of(bclr)
    dr = el.find("a:defRPr", NS)
    if dr is not None:
        d["def"] = rpr_props(dr, col)
    return d


def lst_levels(lst, col):
    """lstStyle / txStyles element -> {level: pPr props}"""
    out = {}
    if lst is None:
        return out
    for lv in range(1, 10):
        e = lst.find(f"a:lvl{lv}pPr", NS)
        if e is not None:
            out[lv] = ppr_props(e, col)
    return out


# ------------------------------------------------------------------ placeholders
def ph_key(sp):
    ph = sp.find("p:nvSpPr/p:nvPr/p:ph", NS)
    if ph is None:
        ph = sp.find("p:nvPicPr/p:nvPr/p:ph", NS)
    if ph is None:
        return None
    t = ph.get("type", "body")
    if t == "ctrTitle":
        t = "title"
    if t == "subTitle":
        t = "body"
    return t, ph.get("idx")


def find_ph(tree, key):
    if tree is None or key is None:
        return None
    t, idx = key
    best = None
    for sp in tree.iter("{%s}sp" % NS["p"]):
        k = ph_key(sp)
        if k is None:
            continue
        if k[0] == t and (idx is None or k[1] == idx):
            return sp
        if k[0] == t and best is None:
            best = sp
    return best


def xfrm_of(sp):
    x = sp.find("p:spPr/a:xfrm", NS)
    if x is None:
        x = sp.find("p:xfrm", NS)
    if x is None:
        return None
    off, ext = x.find("a:off", NS), x.find("a:ext", NS)
    if off is None or ext is None:
        return None
    return dict(x=int(off.get("x")), y=int(off.get("y")), w=int(ext.get("cx")), h=int(ext.get("cy")),
                rot=int(x.get("rot", "0")) / 60000, fh=x.get("flipH") == "1", fv=x.get("flipV") == "1")


# ------------------------------------------------------------------ rendering
class SlideRenderer:
    def __init__(self, deck, name, assets, media_map):
        self.deck, self.name, self.assets, self.media_map = deck, name, assets, media_map
        self.slide = deck.xml(name)
        self.rels = deck.rels(name)
        self.layout_name = next(v for v in self.rels.values() if "slideLayouts/" in v)
        self.layout = deck.xml(self.layout_name)
        self.lrels = deck.rels(self.layout_name)
        self.master_name = next(v for v in self.lrels.values() if "slideMasters/" in v)
        self.master = deck.xml(self.master_name)
        self.mrels = deck.rels(self.master_name)
        cm = self.master.find("p:clrMap", NS)
        clrmap = dict(cm.attrib) if cm is not None else {}
        ov = self.slide.find("p:clrMapOvr/a:overrideClrMapping", NS)
        if ov is not None:
            clrmap = dict(ov.attrib)
        self.col = Colours(deck, clrmap)
        tx = self.master.find("p:txStyles", NS)
        self.tx = {k: lst_levels(tx.find(f"p:{k}Style", NS), self.col) for k in ("title", "body", "other")}
        self.k = deck.k
        self.hidden = self.slide.get("show") == "0"

    def px(self, emu):
        return round(emu * self.k, 2)

    def media(self, rels, rid):
        src = rels.get(rid)
        if not src:
            return None
        if src not in self.media_map:
            out = f"media/{Path(src).name}"
            dst = self.assets / out
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(self.deck.z.read(src))
            self.media_map[src] = out
        return self.media_map[src]

    # -------------------------------------------------- background
    def background(self):
        for tree, rels in ((self.slide, self.rels), (self.layout, self.lrels), (self.master, self.mrels)):
            bg = tree.find("p:cSld/p:bg/p:bgPr", NS)
            if bg is None:
                continue
            blip = bg.find("a:blipFill/a:blip", NS)
            if blip is not None:
                return f"background:#fff url({self.media(rels, blip.get(REMBED))}) center/100% 100% no-repeat;"
            f = bg.find("a:solidFill", NS)
            if f is not None:
                return f"background:{self.col.of(f)};"
        return "background:#fff;"

    # -------------------------------------------------- shapes
    def shapes(self, tree, rels, inherited=False):
        out = []
        tree_root = tree.find("p:cSld/p:spTree", NS)
        for el in tree_root:
            tag = etree.QName(el).localname
            if inherited:                      # layout/master: only non-placeholder decoration
                if tag == "sp" and ph_key(el) is not None:
                    continue
                if tag in ("sp", "pic", "cxnSp"):
                    out.append(self.render(el, tag, rels))
                continue
            out.append(self.render(el, tag, rels))
        return [o for o in out if o]

    def render(self, el, tag, rels):
        if tag == "sp":
            return self.sp(el, rels)
        if tag == "cxnSp":
            return self.cxn(el)
        if tag == "pic":
            return self.pic(el, rels)
        if tag == "graphicFrame":
            return self.frame(el)
        return ""

    def geom_style(self, el, key=None):
        xf = xfrm_of(el)
        if xf is None and key is not None:
            for tree in (self.layout, self.master):
                ph = find_ph(tree, key)
                if ph is not None and xfrm_of(ph) is not None:
                    xf = xfrm_of(ph)
                    break
        if xf is None:
            return None, None
        st = f"left:{self.px(xf['x'])}px;top:{self.px(xf['y'])}px;width:{self.px(xf['w'])}px;height:{self.px(xf['h'])}px;"
        tr = []
        if xf["rot"]:
            tr.append(f"rotate({xf['rot']}deg)")
        if xf["fh"]:
            tr.append("scaleX(-1)")
        if xf["fv"]:
            tr.append("scaleY(-1)")
        if tr:
            st += f"transform:{' '.join(tr)};"
        return st, xf

    def fill_line(self, sppr, style_el=None):
        css = ""
        if sppr is None:
            return css
        geom = sppr.find("a:prstGeom", NS)
        prst = geom.get("prst") if geom is not None else "rect"
        f = sppr.find("a:solidFill", NS)
        if f is not None:
            css += f"background:{self.col.of(f)};"
        elif sppr.find("a:noFill", NS) is None and style_el is not None:
            fr = style_el.find("a:fillRef", NS)
            if fr is not None and fr.get("idx") not in (None, "0"):
                c = self.col.of(fr)
                if c:
                    css += f"background:{c};"
        ln = sppr.find("a:ln", NS)
        if ln is not None and ln.find("a:noFill", NS) is None:
            w = max(1, round(int(ln.get("w", "12700")) * self.k, 1))
            c = self.col.of(ln.find("a:solidFill", NS))
            if c:
                dash = ln.find("a:prstDash", NS)
                ds = "dashed" if dash is not None and dash.get("val") not in ("solid", None) else "solid"
                css += f"border:{w}px {ds} {c};"
        if prst == "roundRect":
            av = sppr.find("a:prstGeom/a:avLst/a:gd", NS)
            adj = 16667
            if av is not None:
                m = re.search(r"val (\d+)", av.get("fmla", ""))
                if m:
                    adj = int(m.group(1))
            css += f"border-radius:calc(min(var(--w),var(--h)) * {adj / 100000:.3f});"
        elif prst == "ellipse":
            css += "border-radius:50%;"
        elif prst == "chevron":
            css += "clip-path:polygon(0 0,80% 0,100% 50%,80% 100%,0 100%,20% 50%);border:none;"
        elif prst == "homePlate":
            css += "clip-path:polygon(0 0,85% 0,100% 50%,85% 100%,0 100%);border:none;"
        return css

    def sp(self, el, rels):
        key = ph_key(el)
        if key and key[0] in ("sldNum", "dt", "ftr"):
            return ""
        style, xf = self.geom_style(el, key)
        if style is None:
            return ""
        sppr = el.find("p:spPr", NS)
        geom = sppr.find("a:prstGeom", NS) if sppr is not None else None
        if geom is not None and geom.get("prst") == "line":
            return self.line_svg(xf, sppr)
        cg = sppr.find("a:custGeom", NS) if sppr is not None else None
        if cg is not None:
            return self.cust_svg(xf, sppr, cg)
        css = style + f"--w:{self.px(xf['w'])}px;--h:{self.px(xf['h'])}px;" + self.fill_line(sppr, el.find("p:style", NS))
        body = el.find("p:txBody", NS)
        inner = self.text(body, key, el) if body is not None else ""
        return f'<div class="sh" style="{css}">{inner}</div>'

    def line_svg(self, xf, sppr):
        ln = sppr.find("a:ln", NS)
        w = max(1, round(int(ln.get("w", "12700")) * self.k, 1)) if ln is not None else 1
        c = self.col.of(ln.find("a:solidFill", NS)) if ln is not None else "#000"
        x1, y1 = self.px(xf["x"]), self.px(xf["y"])
        x2, y2 = x1 + self.px(xf["w"]), y1 + self.px(xf["h"])
        if xf["fh"]:
            x1, x2 = x2, x1
        if xf["fv"]:
            y1, y2 = y2, y1
        tail = ln is not None and ln.find("a:tailEnd", NS) is not None and ln.find("a:tailEnd", NS).get("type") not in (None, "none")
        head = ln is not None and ln.find("a:headEnd", NS) is not None and ln.find("a:headEnd", NS).get("type") not in (None, "none")
        dash = ln.find("a:prstDash", NS) if ln is not None else None
        da = ' stroke-dasharray="6 5"' if dash is not None and dash.get("val") not in ("solid", None) else ""
        mid = f"m{abs(hash((x1, y1, x2, y2))) % 10**8}"
        defs = (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="{max(5, 14 / w)}" markerHeight="{max(5, 14 / w)}" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker></defs>')
        ms = (f' marker-end="url(#{mid})"' if tail else "") + (f' marker-start="url(#{mid})"' if head else "")
        return (f'<svg class="ln" width="1920" height="1080">{defs}<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                f'stroke="{c}" stroke-width="{w}"{da}{ms}/></svg>')

    def cust_svg(self, xf, sppr, cg):
        W, H = self.px(xf["w"]), self.px(xf["h"])
        ln = sppr.find("a:ln", NS)
        stroke = self.col.of(ln.find("a:solidFill", NS)) if ln is not None else None
        sw = max(1, round(int(ln.get("w", "12700")) * self.k, 1)) if ln is not None else 1
        fill = self.col.of(sppr.find("a:solidFill", NS)) or "none"
        paths = []
        for path in cg.findall("a:pathLst/a:path", NS):
            pw, ph = int(path.get("w", xf["w"])) or 1, int(path.get("h", xf["h"])) or 1
            sx, sy = W / pw, H / ph
            d = []
            for seg in path:
                t = etree.QName(seg).localname
                pts = [(round(int(p.get("x")) * sx, 2), round(int(p.get("y")) * sy, 2)) for p in seg.findall("a:pt", NS)]
                if t == "moveTo":
                    d.append("M%s,%s" % pts[0])
                elif t == "lnTo":
                    d.append("L%s,%s" % pts[0])
                elif t == "cubicBezTo":
                    d.append("C" + " ".join("%s,%s" % q for q in pts))
                elif t == "quadBezTo":
                    d.append("Q" + " ".join("%s,%s" % q for q in pts))
                elif t == "close":
                    d.append("Z")
            f = "none" if path.get("fill") == "none" else fill
            paths.append(f'<path d="{" ".join(d)}" fill="{f}" stroke="{stroke or "none"}" stroke-width="{sw}" stroke-linejoin="round"/>')
        return (f'<svg class="ln" style="left:{self.px(xf["x"])}px;top:{self.px(xf["y"])}px" width="{W}" height="{H}" '
                f'viewBox="0 0 {W} {H}">{"".join(paths)}</svg>')

    def cxn(self, el):
        xf = xfrm_of(el)
        sppr = el.find("p:spPr", NS)
        if xf is None or sppr is None:
            return ""
        if sppr.find("a:ln", NS) is None:
            st = el.find("p:style/a:lnRef", NS)
            ln = etree.SubElement(sppr, "{%s}ln" % NS["a"])
            if st is not None:
                f = etree.SubElement(ln, "{%s}solidFill" % NS["a"])
                f.append(st[0])
        return self.line_svg(xf, sppr)

    def pic(self, el, rels):
        style, xf = self.geom_style(el, ph_key(el))
        if style is None:
            return ""
        blip = el.find("p:blipFill/a:blip", NS)
        if blip is None:
            return ""
        src = self.media(rels, blip.get(REMBED))
        crop = el.find("p:blipFill/a:srcRect", NS)
        if crop is not None and any(crop.get(k) for k in "lrtb"):
            l, r, t, b = (int(crop.get(k, "0")) / 100000 for k in "lrtb")
            sw, sh = 1 - l - r, 1 - t - b
            return (f'<div class="pic" style="{style}overflow:hidden"><img src="{src}" alt="" style="position:absolute;'
                    f'width:{100 / sw:.3f}%;height:{100 / sh:.3f}%;left:{-l / sw * 100:.3f}%;top:{-t / sh * 100:.3f}%"></div>')
        return f'<img class="pic" src="{src}" alt="" style="{style}">'

    # -------------------------------------------------- tables
    def frame(self, el):
        style, xf = self.geom_style(el)
        tbl = el.find("a:graphic/a:graphicData/a:tbl", NS)
        if tbl is None or style is None:
            return ""
        cols = [self.px(int(g.get("w"))) for g in tbl.find("a:tblGrid", NS)]
        tpr = tbl.find("a:tblPr", NS)
        sid = tbl.find("a:tblPr/a:tableStyleId", NS)
        ts = self.table_style(sid.text if sid is not None else "#default")
        flags = {k: tpr is not None and tpr.get(k) == "1" for k in ("firstRow", "bandRow", "lastRow")}
        nrows = len(tbl.findall("a:tr", NS))
        rows = []
        for ri, tr in enumerate(tbl.findall("a:tr", NS)):
            h = self.px(int(tr.get("h")))
            cells = []
            for tc in tr.findall("a:tc", NS):
                if tc.get("hMerge") == "1" or tc.get("vMerge") == "1":
                    continue
                span = ""
                if tc.get("gridSpan"):
                    span += f' colspan="{tc.get("gridSpan")}"'
                if tc.get("rowSpan"):
                    span += f' rowspan="{tc.get("rowSpan")}"'
                tcpr = tc.find("a:tcPr", NS)
                css = ts.get("whole", "")
                if flags["bandRow"] and ri % 2 == (1 if flags["firstRow"] else 0):
                    css += ts.get("band1H", "")
                if flags["firstRow"] and ri == 0:
                    css += ts.get("firstRow", "")
                if flags["lastRow"] and ri == nrows - 1:
                    css += ts.get("lastRow", "")
                if tcpr is not None:
                    f = tcpr.find("a:solidFill", NS)
                    if f is not None:
                        css += f"background:{self.col.of(f)};"
                    for side, tagn in (("left", "lnL"), ("right", "lnR"), ("top", "lnT"), ("bottom", "lnB")):
                        ln = tcpr.find(f"a:{tagn}", NS)
                        if ln is not None and ln.find("a:noFill", NS) is None:
                            c = self.col.of(ln.find("a:solidFill", NS))
                            if c:
                                css += f"border-{side}:{max(1, round(int(ln.get('w', '12700')) * self.k, 1))}px solid {c};"

                    if tcpr.get("anchor") == "ctr":
                        css += "vertical-align:middle;"
                    elif tcpr.get("anchor") == "b":
                        css += "vertical-align:bottom;"
                pads = [("marL", "padding-left", 91440), ("marR", "padding-right", 91440), ("marT", "padding-top", 45720), ("marB", "padding-bottom", 45720)]
                for attr, prop, dflt in pads:
                    v = tcpr.get(attr, dflt) if tcpr is not None else dflt
                    css += f"{prop}:{self.px(int(v))}px;"
                inner = self.paras(tc.find("a:txBody", NS), {}, "other", 1.0)
                cells.append(f'<td{span} style="{css}">{inner}</td>')
            rows.append(f'<tr style="height:{h}px">{"".join(cells)}</tr>')
        cg = "".join(f'<col style="width:{w}px">' for w in cols)
        return f'<table class="tb" style="{style}height:auto"><colgroup>{cg}</colgroup>{"".join(rows)}</table>'

    def table_style(self, sid):
        if "ppt/tableStyles.xml" not in self.deck.z.namelist():
            return {}
        root = self.deck.xml("ppt/tableStyles.xml")
        if sid == "#default":
            sid = root.get("def")
        st = next((t for t in root if t.get("styleId") == sid), None)
        if st is None:
            return {}
        out = {}
        for part in ("wholeTbl", "band1H", "firstRow", "lastRow"):
            e = st.find(f"a:{part}", NS)
            if e is None:
                continue
            css = ""
            f = e.find("a:tcStyle/a:fill/a:solidFill", NS)
            if f is not None:
                css += f"background:{self.col.of(f)};"
            bd = e.find("a:tcStyle/a:tcBdr", NS)
            if bd is not None:
                for side, names in (("left", ("left", "insideV")), ("right", ("right", "insideV")),
                                    ("top", ("top", "insideH")), ("bottom", ("bottom", "insideH"))):
                    for nm in names:
                        ln = bd.find(f"a:{nm}/a:ln", NS)
                        if ln is not None and ln.find("a:noFill", NS) is None:
                            c = self.col.of(ln.find("a:solidFill", NS))
                            if c:
                                css += f"border-{side}:{max(1, round(int(ln.get('w', '12700')) * self.k, 1))}px solid {c};"
                                break
            out["whole" if part == "wholeTbl" else part] = css
        return out

    # -------------------------------------------------- text
    def text(self, body, key, sp):
        bpr = body.find("a:bodyPr", NS)
        # inherit bodyPr insets/anchor from placeholders when missing
        chain = [bpr]
        for tree in (self.layout, self.master):
            ph = find_ph(tree, key) if key else None
            if ph is not None:
                chain.append(ph.find("p:txBody/a:bodyPr", NS))
        def bget(attr, dflt):
            for b in chain:
                if b is not None and b.get(attr) is not None:
                    return b.get(attr)
            return dflt
        pad = [self.px(int(bget(a, d))) for a, d in (("tIns", 45720), ("rIns", 91440), ("bIns", 45720), ("lIns", 91440))]
        anchor = {"t": "flex-start", "ctr": "center", "b": "flex-end"}.get(bget("anchor", "t"), "flex-start")
        scale, lnred = 1.0, 0.0
        na = None
        for b in chain:
            if b is not None and b.find("a:normAutofit", NS) is not None:
                na = b.find("a:normAutofit", NS)
                break
        if na is not None:
            scale = int(na.get("fontScale", "100000")) / 100000
            lnred = int(na.get("lnSpcReduction", "0")) / 100000
        wrap = "" if bget("wrap", "square") != "none" else "white-space:nowrap;"
        # lstStyle chain for this shape
        kind = key[0] if key else "other"
        kind = "title" if kind == "title" else ("body" if key else "other")
        levels = []
        levels.append(self.tx[kind])
        for tree in (self.master, self.layout):
            ph = find_ph(tree, key) if key else None
            if ph is not None:
                levels.append(lst_levels(ph.find("p:txBody/a:lstStyle", NS), self.col))
        levels.append(lst_levels(body.find("a:lstStyle", NS), self.col))
        st = self.style_ref_color(sp)
        inner = self.paras(body, levels, kind, scale, lnred, st)
        return (f'<div class="tx" style="padding:{pad[0]}px {pad[1]}px {pad[2]}px {pad[3]}px;'
                f'justify-content:{anchor};{wrap}">{inner}</div>')

    def style_ref_color(self, sp):
        if sp is None:
            return None
        fr = sp.find("p:style/a:fontRef", NS)
        return self.col.of(fr) if fr is not None else None

    def paras(self, body, levels, kind, scale=1.0, lnred=0.0, fontref=None):
        if body is None:
            return ""
        if isinstance(levels, dict):
            levels = [self.tx["other"], levels] if levels else [self.tx["other"]]
        out = []
        auto = {}
        for p in body.findall("a:p", NS):
            ppr = p.find("a:pPr", NS)
            lvl = int(ppr.get("lvl", "0")) + 1 if ppr is not None else 1
            pp = merge(*[lv.get(lvl, {}) for lv in levels], ppr_props(ppr, self.col))
            defr = merge(*[lv.get(lvl, {}).get("def", {}) for lv in levels], pp.get("def", {}))
            if fontref and "color" not in (pp.get("def") or {}):
                defr.setdefault("color", fontref)
            runs = []
            for r in p:
                tag = etree.QName(r).localname
                if tag == "r":
                    rp = merge(defr, rpr_props(r.find("a:rPr", NS), self.col))
                    t = r.find("a:t", NS).text or ""
                    runs.append(self.span(t, rp, scale))
                elif tag == "br":
                    runs.append("<br>")
                elif tag == "fld":
                    rp = merge(defr, rpr_props(r.find("a:rPr", NS), self.col))
                    t = r.find("a:t", NS)
                    runs.append(self.span(t.text if t is not None else "", rp, scale))
            endr = merge(defr, rpr_props(p.find("a:endParaRPr", NS), self.col))
            size = endr.get("sz", 18) * scale
            css = f"text-align:{ {'l': 'left', 'ctr': 'center', 'r': 'right', 'just': 'justify'}.get(pp.get('algn', 'l'), 'left') };"
            lh = pp.get("lnSpc", 1.0) * (1 - lnred)
            css += f"line-height:{max(0.8, lh * 1.2):.3f};"
            if pp.get("spcBef"):
                css += f"margin-top:{pp['spcBef'] * scale * 1.333:.1f}px;"
            if pp.get("spcAft"):
                css += f"margin-bottom:{pp['spcAft'] * scale * 1.333:.1f}px;"
            marl = self.px(int(pp.get("marL", "0")))
            ind = self.px(int(pp.get("indent", "0")))
            bu = pp.get("bu")
            bullet = ""
            if bu and runs:
                if bu == "#auto":
                    auto[lvl] = auto.get(lvl, 0) + 1
                    ch = f"{auto[lvl]}."
                else:
                    ch = html.escape(bu)
                bc = pp.get("buClr") or defr.get("color") or "#000"
                bullet = f'<span class="bu" style="width:{max(0, -ind)}px;color:{bc}">{ch}</span>'
            css += f"padding-left:{marl}px;text-indent:{ind if not bullet else 0}px;"
            if bullet:
                css += f"margin-left:{ind}px;padding-left:{marl}px;"
            if not runs:
                out.append(f'<p style="{css}font-size:{size * 2.6667 / 2:.2f}px;min-height:1em"><br></p>')
            else:
                out.append(f'<p style="{css}">{bullet}{"".join(runs)}</p>')
        return "".join(out)

    def span(self, t, rp, scale):
        sz = rp.get("sz", 18) * scale
        css = f"font-size:{sz * 12700 * self.k:.2f}px;"          # 1 pt = 12700 EMU
        css += f"font-family:{font_css(rp.get('font', 'Arial'))};"
        if rp.get("color"):
            css += f"color:{rp['color']};"
        if rp.get("b"):
            css += "font-weight:700;"
        if rp.get("i"):
            css += "font-style:italic;"
        if rp.get("u"):
            css += "text-decoration:underline;"
        if rp.get("cap") == "all":
            css += "text-transform:uppercase;"
        if rp.get("baseline"):
            css += f"vertical-align:{'super' if rp['baseline'] > 0 else 'sub'};font-size:{sz * 12700 * self.k * 0.7:.2f}px;"
        if rp.get("hl"):
            css += f"background:{rp['hl']};"
        return f'<span style="{css}">{html.escape(t)}</span>'

    def build(self):
        parts = []
        parts += self.shapes(self.master, self.mrels, inherited=True) if self.layout.get("showMasterSp") != "0" else []
        parts += self.shapes(self.layout, self.lrels, inherited=True)
        parts += self.shapes(self.slide, self.rels)
        return self.background(), "".join(parts)


TEMPLATE = Path(__file__).with_name("template.html")


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    deck = Deck(a[0])
    out = Path(a[a.index("--out") + 1]) if "--out" in a else Path(__file__).resolve().parents[1] / "site"
    videos = json.loads(Path(a[a.index("--videos") + 1]).read_text()) if "--videos" in a else []
    out.mkdir(parents=True, exist_ok=True)
    if (out / "media").exists():
        shutil.rmtree(out / "media")
    media_map = {}
    sections = []
    n = 0
    for name in deck.slides:
        sr = SlideRenderer(deck, name, out, media_map)
        if sr.hidden:
            continue
        n += 1
        bg, body = sr.build()
        sections.append(f'<section class="slide" data-n="{n}" style="{bg}">{body}</section>')
        for v in [v for v in videos if v["after"] == n]:
            sections.append(
                f'<section class="slide anim graph" data-anim="1"><video src="{v["src"]}" preload="metadata" muted playsinline'
                f'{" poster=" + chr(34) + v["poster"] + chr(34) if v.get("poster") else ""}></video>'
                f'<div class="anim-title">{html.escape(v.get("title", ""))}</div></section>')
    page = TEMPLATE.read_text(encoding="utf-8").replace("<!--SLIDES-->", "\n".join(sections))
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{n} slides + {len(sections) - n} animation slides -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
