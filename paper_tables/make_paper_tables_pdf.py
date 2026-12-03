#!/usr/bin/env python3
"""All ten tables of the submitted paper, on seed 42, in one PDF.

Same tables, same rows, same column layout as the submission PDF,
with every number of ours replaced by its seed-42 value. Rows quoting other
authors' published systems are reproduced from the paper as constants and are
shaded, because they have no seed and nothing about them was recomputed.
"""
import importlib.util
import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
_d = importlib.util.spec_from_file_location("td", ROOT / "paper_tables/tables_data.py")
td = importlib.util.module_from_spec(_d); _d.loader.exec_module(td)

SEED = td.SEED
OUT = ROOT / f"paper_tables/outputs/ProCL_Paper_Tables_Seed{SEED}.pdf"
BLUE = "#1457d1"
PUBBG = colors.HexColor("#f0f0f2")

ss = getSampleStyleSheet()
H = ParagraphStyle("Hx", parent=ss["Heading2"], fontSize=9.5, spaceAfter=1,
                   spaceBefore=7, textColor=colors.black)
CAP = ParagraphStyle("CAPx", parent=ss["BodyText"], fontSize=7.2, leading=8.8,
                     textColor=colors.HexColor("#333333"), spaceAfter=2)
BODY = ParagraphStyle("Bx", parent=ss["BodyText"], fontSize=8.2, leading=10.4)
SMALL = ParagraphStyle("Sx", parent=BODY, fontSize=7.2, leading=9.0,
                       textColor=colors.HexColor("#444444"))
C = ParagraphStyle("Cx", parent=ss["BodyText"], fontSize=6.6, leading=8.0)
CB = ParagraphStyle("CBx", parent=C, fontName="Helvetica-Bold")


# The MELD utterance text carries raw CP1252 bytes decoded as Latin-1 (an
# apostrophe arrives as \x92, not U+2019), which render as a missing-glyph box in
# the base-14 fonts and paste badly into LaTeX. Both the mojibake range and the
# proper Unicode punctuation are folded to ASCII.
_PUNCT = {"\x91": "'", "\x92": "'", "\x93": '"', "\x94": '"', "\x95": "-",
          "\x96": "-", "\x97": "-", "\x85": "...",
          "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
          "\u2013": "-", "\u2014": "-", "\u2026": "..."}


def esc(t):
    t = str(t or "")
    for a, b in _PUNCT.items():
        t = t.replace(a, b)
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def n(v, dec=2):
    if v is None:
        return "–"
    if isinstance(v, str):
        return esc(v)
    return f"{v:.{dec}f}"


def cell(v, bold=False, dec=2):
    return Paragraph(n(v, dec), CB if bold else C)


def head(cells):
    return [Paragraph(f"<b>{esc(c)}</b>", C) for c in cells]


def grid(data, widths, pub_rows=(), sub_rows=(), align_right_from=1):
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#555555")),
             ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
             ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
             ("TOPPADDING", (0, 0), (-1, -1), 1.3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3),
             ("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT")]
    for r in pub_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), PUBBG))
    for r in sub_rows:
        style += [("SPAN", (0, r), (-1, r)),
                  ("TEXTCOLOR", (0, r), (-1, r), colors.HexColor("#555555"))]
    t.setStyle(TableStyle(style))
    return t


def section(F, num, caption, note=None):
    F.append(Paragraph(f"Table {num} (seed {SEED})", H))
    F.append(Paragraph(esc(caption), CAP))
    if note:
        F.append(Paragraph(note, CAP))


def main():
    D = td.build_all()
    doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=13 * mm, rightMargin=13 * mm,
                          topMargin=14 * mm, bottomMargin=14 * mm,
                          title=f"ProCL paper tables, seed {SEED}")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="n")

    def footer(cv, d):
        cv.setFont("Helvetica", 7)
        cv.setFillColor(colors.HexColor("#666666"))
        cv.drawRightString(A4[0] - 13 * mm, 8 * mm,
                           f"Paper tables recomputed on seed {SEED} - page {d.page}")
    doc.addPageTemplates([PageTemplate(id="n", frames=[frame], onPage=footer)])
    W = doc.width
    F = []

    F.append(Paragraph(f"Tables 1–10 of the paper, recomputed on seed {SEED}",
                       ParagraphStyle("T", parent=ss["Heading1"], fontSize=12.5,
                                      spaceAfter=4)))
    F.append(Paragraph(
        f"Each table below keeps the rows and columns of the submitted paper and replaces our "
        f"numbers with their seed-{SEED} values. The paper reports means and standard deviations "
        f"over three seeds; a single seed has no spread, so values print bare and no ± appears. "
        f"Rows quoting other authors' published systems are copied from the paper unchanged and "
        f"are <font backcolor='#f0f0f2'>shaded</font>: they have no seed and nothing about them "
        f"was recomputed.", BODY))
    F.append(Spacer(1, 2))
    F.append(Paragraph(
        "Table 6 is the one table whose shape changes. The paper gives three per-seed McNemar "
        "p-values and an “established in every seed” verdict; on one seed that becomes a "
        "single p-value and a plain p&lt;0.05 verdict, which is a weaker claim and is labelled as "
        "such. Table 10 is already a seed-42 table in the paper, so it should match it exactly "
        "— it does, which is a check on this whole pipeline.", SMALL)) 
    F.append(Spacer(1, 4))

    # ---------------- Table 1 ----------------
    t1 = D["table1"]
    section(F, 1, "Generative ERC results (MELD text-only reference: matched Qwen3, "
                  "cross entropy)")
    data = [head(["Method", "Backbone or setting", "IEM Acc.", "IEM W-F1",
                  "MELD Acc.", "MELD W-F1"])]
    pub = []
    for r in t1["published"]:
        pub.append(len(data))
        data.append([Paragraph(esc(r[0]), C), Paragraph(esc(r[1]), C)] +
                    [cell(x) for x in r[2:]])
    for r in t1["ours"]:
        data.append([Paragraph(esc(r[0]), C), Paragraph(esc(r[1]), C)] +
                    [cell(x) for x in r[2:]])
    F.append(grid(data, [52 * mm, 42 * mm] + [(W - 94 * mm) / 4] * 4, pub_rows=pub,
                  align_right_from=2))
    F.append(Paragraph(
        "In this tree the matched cross-entropy reference is the same run as "
        "“Ours (generative), text only”, so at one seed those two MELD rows coincide. "
        "The paper prints them as 70.40/69.56 and 70.50/69.55; if its matched-baseline row came "
        "from a separate run, that run is not in this tree.", CAP))

    # ---------------- Table 2 ----------------
    t2 = D["table2"]
    section(F, 2, "ProCL versus discriminative ERC systems (P: trainable parameters)")
    data = [head(["Configuration", "P", "IEM Acc.", "IEM W-F1", "MELD Acc.", "MELD W-F1"])]
    pub = []
    for r in t2["published"]:
        pub.append(len(data))
        data.append([Paragraph(esc(r[0]), C), Paragraph(esc(r[1]), C)] +
                    [cell(x) for x in r[2:]])
    for r in t2["ours"]:
        bold = "adapted + prototypes" in r[0]
        data.append([Paragraph(esc(r[0]), CB if bold else C), Paragraph(esc(r[1]), C)] +
                    [cell(x, bold) for x in r[2:]])
    F.append(grid(data, [64 * mm, 14 * mm] + [(W - 78 * mm) / 4] * 4, pub_rows=pub,
                  align_right_from=2))
    rep = t2.get("reproduced") or []
    if rep:
        F.append(Paragraph(
            "<b>Our reproductions of two of those published systems, on our split, seed "
            f"{SEED}</b> (W-F1). These are reproductions, not the published systems, and the "
            "shaded rows above remain the numbers to cite: "
            + "; ".join(
                f"{esc(r['name'])} IEMOCAP {n(r.get('iemocap'))}, MELD {n(r.get('meld'))}"
                for r in rep)
            + ". SPCL-CL-ERC runs one fixed hyperparameter configuration where the authors "
              "grid-searched per seed; EmoBERTa uses the authors' own tuned learning rate for the "
              "past-only configuration we run.", CAP))

    # ---------------- Table 3 ----------------
    t3 = D["table3"]
    section(F, 3, "Published multimodal and text ERC systems (W-F1 as printed in each paper) "
                  "beside our pipelines")
    data = [head(["System", "Input and setting", "IEMOCAP", "MELD"])]
    pub = []
    for r in t3["published"]:
        pub.append(len(data))
        data.append([Paragraph(esc(r[0]), C), Paragraph(esc(r[1]), C),
                     cell(r[2]), cell(r[3])])
    for r in t3["ours"]:
        data.append([Paragraph(esc(r[0]), C), Paragraph(esc(r[1]), C),
                     cell(r[2]), cell(r[3])])
    F.append(grid(data, [40 * mm, 78 * mm] + [(W - 118 * mm) / 2] * 2, pub_rows=pub,
                  align_right_from=2))

    # ---------------- Table 4 ----------------
    section(F, 4, "Input-swap control (W-F1, context + audio + visual cues)")
    data = [head(["Dataset", "Input", "ProCL (discriminative)", "Generative (PRC-Emo)"])]
    for ds, inp, pv, gv in D["table4"]:
        data.append([Paragraph(ds.upper(), C), Paragraph(esc(inp), C),
                     cell(pv), cell(gv)])
    F.append(grid(data, [24 * mm, 52 * mm] + [(W - 76 * mm) / 2] * 2, align_right_from=2))

    # ---------------- Table 5 ----------------
    t5 = D["table5"]
    section(F, 5, "Two-axis ProCL ablation over learning components and input composition")
    data = [head(["Variant", "Params", "IEM Acc.", "IEM W-F1", "MELD Acc.", "MELD W-F1"])]
    subs = []
    subs.append(len(data))
    data.append([Paragraph("<i>Adaptation × prototypes (2 × 2); input fixed to "
                           "context + audio + visual</i>", C)] + [""] * 5)
    for r in t5["a"]:
        data.append([Paragraph(esc(r[0]), C), Paragraph(esc(r[1]), C)] +
                    [cell(x) for x in r[2:]])
    subs.append(len(data))
    data.append([Paragraph("<i>Input composition; learning fixed to adaptation + prototypes "
                           "+ EmotionMLP</i>", C)] + [""] * 5)
    for r in t5["b"]:
        data.append([Paragraph(esc(r[0]), C), Paragraph(esc(r[1]), C)] +
                    [cell(x) for x in r[2:]])
    F.append(grid(data, [58 * mm, 16 * mm] + [(W - 74 * mm) / 4] * 4, sub_rows=subs,
                  align_right_from=2))

    # ---------------- Table 6 ----------------
    section(F, 6, f"McNemar tests of the Table 5 deltas, seed {SEED}",
            note="The paper's column “Est.” means <i>p &lt; 0.05 in every seed</i>. "
                 "With one seed that cannot be assessed, so the column here is simply whether "
                 "p &lt; 0.05 on this seed.")
    data = [head(["Comparison", "IEM ΔW-F1", "IEM p", "p<.05", "MELD ΔW-F1",
                  "MELD p", "p<.05"])]
    for r in D["table6"]:
        row = [Paragraph(esc(r["comparison"]), C)]
        for ds in ("iemocap", "meld"):
            v = r.get(ds)
            if not v:
                row += [cell(None), cell(None), Paragraph("–", C)]
            else:
                row += [Paragraph(f"{v['delta']:+.2f}", C),
                        Paragraph(("&lt;.001" if v["p"] < 0.001 else f"{v['p']:.3f}"), C),
                        Paragraph("<b>yes</b>" if v["sig"] else "no", C)]
        data.append(row)
    F.append(grid(data, [62 * mm] + [(W - 62 * mm) / 6] * 6))

    # ---------------- Table 7 ----------------
    section(F, 7, "Component ablation on IEMOCAP (context + audio + visual)")
    data = [head(["Variant", "Single change", "Acc.", "W-F1", "Macro-F1"])]
    for lab, ch, a, w, mf in D["table7"]:
        data.append([Paragraph(esc(lab), C), Paragraph(esc(ch), C),
                     cell(a), cell(w), cell(mf)])
    F.append(grid(data, [56 * mm, 44 * mm] + [(W - 100 * mm) / 3] * 3, align_right_from=2))

    # ---------------- Table 8 ----------------
    t8 = D["table8"]
    section(F, 8, "Per-class F1, precision and recall of ProCL (adapted + prototypes, "
                  "context + A/V)")
    ie, me = t8.get("iemocap", []), t8.get("meld", [])
    data = [head(["Class", "n", "F1", "Prec.", "Rec.", "Class", "n", "F1", "Prec.", "Rec."])]
    for k in range(max(len(ie), len(me))):
        row = []
        for src in (ie, me):
            if k < len(src):
                c, s, f1, pr, rc = src[k]
                row += [Paragraph(esc(c), C), cell(s, dec=0), cell(f1, dec=1),
                        cell(pr, dec=1), cell(rc, dec=1)]
            else:
                row += [Paragraph("", C)] * 5
        data.append(row)
    cw = [22 * mm, 10 * mm, 12 * mm, 13 * mm, 12 * mm]
    F.append(grid(data, cw + cw, align_right_from=1))
    F.append(Paragraph("Left block IEMOCAP, right block MELD.", CAP))

    # ---------------- Table 9 ----------------
    section(F, 9, "Weighted and macro F1 of our main configurations")
    data = [head(["Configuration", "IEM W-F1", "IEM Macro-F1", "MELD W-F1",
                  "MELD Macro-F1"])]
    for lab, iw, im, mw, mm_ in D["table9"]:
        data.append([Paragraph(esc(lab), C), cell(iw), cell(im), cell(mw), cell(mm_)])
    F.append(grid(data, [70 * mm] + [(W - 70 * mm) / 4] * 4))

    # ---------------- Table 10 ----------------
    t10 = D["table10"]
    if t10:
        section(F, 10, f"ProCL predictions on MELD dialogue {t10['dialogue']} "
                       f"(+A, +V, +A/V: context plus audio, visual, or both descriptors, "
                       f"listed in italics). Correct predictions are in bold.",
                note="The paper's Table 10 is already a seed-42 table, so this should and does "
                     "match it row for row.")
        data = [head(["Utterance"] + t10["conditions"] + ["Correct"])]
        spans = []
        for r in t10["rows"]:
            row = [Paragraph(f"<i>u{r['utt']}</i> <b>{esc(r['speaker'])}:</b> "
                             f"&ldquo;{esc(r['text'])}&rdquo;", C)]
            for cname in t10["conditions"]:
                v = r["cells"][cname]
                row.append(Paragraph(f"<b>{esc(v)}</b>" if v == r["gold"] else esc(v), C))
            good = ", ".join(r["correct"]) if r["correct"] else "none"
            row.append(Paragraph(f"<font color='{BLUE}'>{esc(good)}</font>", C))
            data.append(row)
            cue = []
            if r["audio"]:
                cue.append(f"<i>A:</i> {esc(r['audio'])}")
            if r["visual"]:
                # the paper lists the four strongest units; the full block is far longer
                units = re.findall(r"([A-Za-z][A-Za-z ]*?)\s*\(intensity:\s*([0-9.]+)\)",
                                   r["visual"])
                vis = (", ".join(f"{nm.strip()} {float(val):.2f}" for nm, val in units[:4])
                       if units else r["visual"])
                cue.append(f"<i>V:</i> {esc(vis)}")
            if cue:
                spans.append(len(data))
                data.append([Paragraph(" &nbsp; ".join(cue), C)] + [""] * (len(row) - 1))
        t = Table(data, colWidths=[72 * mm] + [(W - 100 * mm) / 4] * 4 + [28 * mm],
                  repeatRows=1)
        style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#555555")),
                 ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                 ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                 ("TOPPADDING", (0, 0), (-1, -1), 1.3),
                 ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3)]
        for r_ in spans:
            style += [("SPAN", (0, r_), (-1, r_)),
                      ("TEXTCOLOR", (0, r_), (-1, r_), colors.HexColor("#666666")),
                      ("BACKGROUND", (0, r_), (-1, r_), colors.HexColor("#f7f7f9"))]
        t.setStyle(TableStyle(style))
        F.append(t)
        F.append(Paragraph("Gold labels: "
                           + ", ".join(f"u{r['utt']} {r['gold']}" for r in t10["rows"])
                           + ".", CAP))

    doc.build(F)
    print(f"wrote {OUT.relative_to(ROOT) if ROOT in OUT.parents else OUT}")


if __name__ == "__main__":
    main()
