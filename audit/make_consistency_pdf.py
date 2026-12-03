#!/usr/bin/env python
"""Render the paper <-> repository consistency audit as a PDF.

Reads the machine-checked results that scripts/verify_paper_tables.py writes and
lays them out with the narrative findings. Regenerate both with:

    python scripts/verify_paper_tables.py --json audit/outputs/consistency_report.json
    python audit/make_consistency_pdf.py
"""
import json, os, sys
from collections import OrderedDict

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "audit", "outputs", "consistency_report.json")
OUT  = os.path.join(REPO, "audit", "outputs", "consistency_report.pdf")

INK, MUTE = colors.HexColor("#1a1a1a"), colors.HexColor("#5b6472")
RULE, BAND = colors.HexColor("#c8cdd6"), colors.HexColor("#eef1f5")
GOOD, BAD  = colors.HexColor("#1b6b3a"), colors.HexColor("#a3251b")
WARN       = colors.HexColor("#8a5a00")

ss = getSampleStyleSheet()
def st(name, size, leading, **kw):
    return ParagraphStyle(name, parent=ss["BodyText"], fontName=kw.pop("font", "Helvetica"),
                          fontSize=size, leading=leading, textColor=kw.pop("color", INK),
                          alignment=kw.pop("align", TA_LEFT), **kw)

H1   = st("H1", 17, 21, font="Helvetica-Bold", spaceAfter=2)
SUB  = st("SUB", 9.5, 13, color=MUTE, spaceAfter=10)
H2   = st("H2", 12, 15, font="Helvetica-Bold", spaceBefore=13, spaceAfter=5)
H3   = st("H3", 10, 13, font="Helvetica-Bold", spaceBefore=9, spaceAfter=3)
BODY = st("BODY", 9, 12.6, spaceAfter=5)
NOTE = st("NOTE", 8.2, 11.4, color=MUTE, spaceAfter=5)
CELL = st("CELL", 7.8, 10)
CELLB= st("CELLB", 7.8, 10, font="Helvetica-Bold")
MONO = st("MONO", 7.4, 9.6, font="Courier")

def P(t, s=BODY): return Paragraph(t, s)

def grid(data, widths, align=None, header=True, zebra=True, size=7.8):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    cmd = [("FONTSIZE", (0,0), (-1,-1), size),
           ("TEXTCOLOR", (0,0), (-1,-1), INK),
           ("VALIGN", (0,0), (-1,-1), "TOP"),
           ("TOPPADDING", (0,0), (-1,-1), 2.6),
           ("BOTTOMPADDING", (0,0), (-1,-1), 2.6),
           ("LEFTPADDING", (0,0), (-1,-1), 4),
           ("RIGHTPADDING", (0,0), (-1,-1), 4),
           ("LINEBELOW", (0,0), (-1,0), 0.7, RULE) if header else ("NOP",(0,0),(0,0)),
           ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold" if header else "Helvetica"),
           ("LINEBELOW", (0,1), (-1,-2), 0.25, colors.HexColor("#e6e9ee")),
           ("GRID", (0,0), (-1,-1), 0, colors.white)]
    cmd = [c for c in cmd if c[0] != "NOP"]
    if zebra:
        for i in range(1 + (1 if header else 0), len(data), 2):
            cmd.append(("BACKGROUND", (0,i), (-1,i), BAND))
    for col, a in (align or {}).items():
        cmd.append(("ALIGN", (col,0), (col,-1), a))
    t.setStyle(TableStyle(cmd))
    return t

# ---------------------------------------------------------------- data
if not os.path.exists(DATA):
    sys.exit(f"missing {DATA}\nrun: python scripts/verify_paper_tables.py --json {DATA}")
rep = json.load(open(DATA))
checks, summary = rep["checks"], rep["summary"]

TNAME = OrderedDict([
 ("T2","Table 2 - dataset statistics"), ("T3","Table 3 - generative ERC results"),
 ("T4","Table 4 - ProCL vs discriminative"), ("T5","Table 5 - published systems"),
 ("T6","Table 6 - input-swap control"), ("T7","Table 7 - two-axis ablation"),
 ("T8","Table 8 - McNemar deltas"), ("T9","Table 9 - component ablation"),
 ("T10","Table 10 - per-class metrics"), ("T11","Table 11 - weighted / macro F1"),
 ("T13","Table 13 - cohort analysis"), ("T16","Table 16 - channel gains"),
 ("S5.1","Sec 5.1 - margins, as printed"), ("S5.1-fix","Sec 5.1 - margins on ctx + A/V"),
 ("S5.3","Sec 5.3 - articulation AUs"), ("S5.7","Sec 5.7 - error analysis"),
 ("F2","Fig. 2 - representation geometry"),
])
MAIN = {"T3":"1","T4":"2","T5":"3","T6":"4","T7":"5","T9":"6","T10":"7",
        "T12":"8","T14":"9","T2":"-","T8":"S5.3 text","T11":"S5.4 text",
        "T13":"S5.6 text","T16":"S5.6 text","S5.1":"S5.1 text","S5.1-fix":"S5.1 text",
        "S5.3":"-","S5.7":"-","F2":"Fig. 2"}

tot = {"match":0, "match (rounding)":0, "MISMATCH":0, "MISSING":0}
for c in summary.values():
    for k in tot: tot[k] += c.get(k, 0)
NCHK = sum(tot.values())
OK = tot["match"] + tot["match (rounding)"]

# ---------------------------------------------------------------- document
doc = BaseDocTemplate(OUT, pagesize=A4,
                      leftMargin=17*mm, rightMargin=17*mm,
                      topMargin=15*mm, bottomMargin=15*mm,
                      title="ProCL - paper / repository consistency audit",
                      author="Anonymous Author(s)")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")

def deco(canvas, docu):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(MUTE)
    canvas.drawString(doc.leftMargin, 9*mm,
                      "ProCL - paper / repository consistency audit")
    canvas.drawRightString(A4[0]-doc.rightMargin, 9*mm, f"page {docu.page}")
    canvas.setStrokeColor(RULE); canvas.setLineWidth(0.4)
    canvas.line(doc.leftMargin, 12*mm, A4[0]-doc.rightMargin, 12*mm)
    canvas.restoreState()

doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=deco)])
S = []

# ---- title
S += [P("ProCL &ndash; paper / repository consistency audit", H1),
      P("<b>Paper:</b> Paper/PAKDD_All_Results.pdf (full-results appendix, 22 pages, Tables 1&ndash;16, Figs 1&ndash;3) &nbsp;&middot;&nbsp; "
        "<b>Cross-referenced:</b> Paper/PAKDD_Final.pdf (main submission, Tables 1&ndash;9) &nbsp;&middot;&nbsp; "
        "<b>Repository:</b> github.com/kajareprajwal1143/procl-test", SUB)]

# ---- verdict
S += [P("1&nbsp;&nbsp;Headline verdict", H2),
      P(f"Every number our side of the appendix prints was recomputed from the committed artifacts: "
        f"<b>{NCHK} checks</b>, of which <b>{OK} reproduce</b> "
        f"({tot['match']} to the printed precision, {tot['match (rounding)']} within one rounding step) and "
        f"<b>{tot['MISMATCH']} do not</b>. Nothing is unverifiable: every cited artifact is present and readable.", BODY),
      P("The failures are not scattered. They fall entirely inside <b>three tables and one figure</b> "
        "&ndash; appendix Tables 3, 4 and 7 (main-paper Tables 1, 2 and 5) and Figure 2. "
        "Every other table, including all of the error and cohort analysis, reproduces exactly. "
        "Section 4 explains why: the paper carries <b>two different number sets</b> for the same runs, and the "
        "repository agrees with one of them throughout.", BODY)]

rows = [["Appendix", "Main", "Subject", "Checks", "Repro.", "Fail", "Verdict"]]
for k, label in TNAME.items():
    c = summary.get(k)
    if not c: continue
    n = sum(c.values()); ok = c.get("match",0)+c.get("match (rounding)",0); bad = c.get("MISMATCH",0)+c.get("MISSING",0)
    subj = label.split(" - ",1)[1] if " - " in label else label
    tag = label.split(" - ")[0]
    v = "reproduces" if bad == 0 else ("does NOT reproduce" if ok == 0 else "partly")
    rows.append([tag, MAIN.get(k,"-"), subj, str(n), str(ok), str(bad),
                 Paragraph(f'<font color="{(GOOD if bad==0 else BAD).hexval()}">{v}</font>', CELLB)])
rows.append(["", "", "TOTAL", str(NCHK), str(OK), str(tot["MISMATCH"]+tot["MISSING"]), ""])
t = grid(rows, [20*mm, 17*mm, 56*mm, 15*mm, 15*mm, 12*mm, 31*mm],
         align={3:"CENTER",4:"CENTER",5:"CENTER"})
t.setStyle(TableStyle([("FONTNAME",(0,len(rows)-1),(-1,len(rows)-1),"Helvetica-Bold"),
                       ("LINEABOVE",(0,len(rows)-1),(-1,len(rows)-1),0.7,RULE),
                       ("BACKGROUND",(0,len(rows)-1),(-1,len(rows)-1),colors.white)]))
S += [t, Spacer(1, 3*mm),
      P("&ldquo;Repro.&rdquo; counts values matching to the precision printed, or within one rounding step. "
        "Main-paper numbering is from PAKDD_Final.pdf; &ldquo;-&rdquo; means the appendix table has no main-paper counterpart.", NOTE)]

# ---- part 2: missing from repo
S += [P("2&nbsp;&nbsp;In the paper, not reproducible from the repository", H2),
      P("These are the only appendix values the repository cannot produce. In each case the run the table "
        "names <i>is</i> committed &ndash; the file is there and loads &ndash; but the number it yields differs "
        "from the printed one. So this is a <b>disagreement between artifact and print</b>, not a missing artifact.", BODY)]

for tk, title, note in [
    ("T3", "Appendix Table 3 / main Table 1 &ndash; generative ERC results",
     "13 of our 14 values differ. Note the last row: the printed focal-loss pair (69.96 / 68.99) is "
     "<b>exactly</b> what <tt>gen__meld__aud_vis__seed42</tt> scores, while the actual focal run "
     "<tt>t3__gen__meld__focal__seed42</tt> scores 69.46 / 68.48. That row appears to carry the "
     "audio-visual run's numbers."),
    ("T4", "Appendix Table 4 / main Table 2 &ndash; ProCL vs discriminative systems",
     "All 24 of our values differ, by between 0.06 and 2.76. The literature rows (DAG-ERC, EmoBERTa, "
     "SACL-LSTM, CBERL, SPCL-CL-ERC) are quoted from their own papers and were not checked."),
    ("T7", "Appendix Table 7 / main Table 5 &ndash; two-axis ablation",
     "35 of 36 values differ. This is the table Table 8 claims to be testing, yet Table 8's deltas "
     "reproduce exactly and these absolute values do not &ndash; see section 4."),
    ("F2", "Figure 2 &ndash; representation geometry (cosine silhouette, 4096-d)",
     "All four silhouettes differ. The repository already documents this: <tt>results/summary/geometry.json</tt> "
     "records that &ldquo;the silhouettes printed in the paper's figure came from separate single-seed runs &hellip; "
     "so they differ slightly&rdquo;. The direction and the qualitative claim (adaptation raises the silhouette; "
     "MELD is unstructured when frozen) hold in both."),
]:
    bad = [c for c in checks if c["table"] == tk and c["verdict"] in ("MISMATCH","MISSING")]
    if not bad: continue
    body = [P(title, H3), P(note, NOTE)]
    r = [["Row", "Column", "Paper", "Repository", "Delta"]]
    for c in bad:
        fmt = "%.4f" if tk == "F2" else "%.2f"
        r.append([Paragraph(c["row"], CELL), Paragraph(c["column"], CELL),
                  fmt % c["paper"],
                  "-" if c["repo"] is None else fmt % c["repo"],
                  "-" if c["delta"] is None else ("%+.4f" if tk=="F2" else "%+.2f") % c["delta"]])
    body.append(grid(r, [54*mm, 32*mm, 22*mm, 26*mm, 22*mm],
                     align={2:"RIGHT",3:"RIGHT",4:"RIGHT"}))
    S += [KeepTogether(body) if len(r) < 14 else body[0], Spacer(1,1*mm)]
    if len(r) >= 14:
        S += body[1:] + [Spacer(1,2*mm)]

S += [PageBreak()]

# ---- part 3: in repo not in paper
S += [P("3&nbsp;&nbsp;In the repository, not in the paper", H2),
      P("Nothing here is an error &ndash; a reproduction package may ship more than it prints. "
        "It is listed so the paper&rsquo;s coverage of the repository is explicit, and because two entries "
        "(marked &dagger;) reference numbers that no longer exist in the current paper.", BODY)]
extra = [["Artifact", "What it holds", "In the appendix?"],
 ["results/procl/*__valid.json (6)", "validation-split counterparts of the five ablation runs and the no-mouth-AU run", "no - cited only as Table 9's companions"],
 ["qualitative/outputs/wins/examples.json", "1,075 seed-42 wins (495 IEMOCAP + 580 MELD) with cues, cohorts and every comparator's prediction", "Table 14 prints 8, drawn from the 281-case five-seed set"],
 ["results/summary/qualitative_examples.json", "127 dialogues printed under all four input compositions", "Table 12 prints 1 (MELD 1187)"],
 ["cohort_baselines.* (EmoBERTa columns)", "a third baseline, with per-cohort deltas and significance", "Table 13 prints only dGen and dSPCL"],
 ["error_analysis/outputs/error_categories.*&nbsp;&dagger;", "error-category rates with a 'paper %' column and deltas up to 6 points", "no table in this appendix carries these rates"],
 ["error_analysis/outputs/modality_disturbance.*", "escalation shares, cohort membership of broken rows, pair adjudication", "partly - its fusion and sign-test values back Sec 5.7"],
 ["qualitative/outputs/qualitative_patterns.*", "prosodic profile of wins and failures per corpus", "partly - backs Sec 5.6 prose, no table"],
 ["results/summary/ duplicates (4 files)&nbsp;&dagger;", "byte-identical copies of cohort_baselines, qualitative_patterns, modality_error_analysis, error_categories", "n/a - redundant copies"],
]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(extra)], [52*mm, 76*mm, 48*mm]), Spacer(1,3*mm),
      P("&dagger; <b>error_categories</b> compares its recomputed rates against a <i>&ldquo;paper %&rdquo;</i> column "
        "(for example &ldquo;withheld facial evidence 45.7 vs 40&rdquo;, &ldquo;human disagreement NOT COMPUTABLE vs 56&rdquo;) "
        "and reports <i>&ldquo;errors/seed 481 (submitted: 473)&rdquo;</i> on IEMOCAP and <i>953 (submitted: 910)</i> on MELD. "
        "Those reference figures are not in PAKDD_All_Results.pdf, so the file is anchored to an earlier draft. "
        "The four duplicated summary files are byte-identical to their canonical copies.", NOTE)]

# ---- part 4: the two number sets
S += [P("4&nbsp;&nbsp;Why Tables 3, 4 and 7 fail: the paper carries two number sets", H2),
      P("Appendix Tables 4 and 7 disagree with appendix Tables 5, 8, 9 and 11 <b>about the same runs</b>. "
        "This is internal to the paper and visible without the repository at all.", BODY)]
S += [P("4.1&nbsp;&nbsp;The same configuration, two values", H3)]
two = [["Configuration", "Tables 4 / 7", "Tables 5 / 11", "Repository", "Agrees with"],
 ["ProCL adapted+proto, context + A (IEMOCAP W-F1)", "70.85", "69.94", "69.94", "Tables 5 / 11"],
 ["ProCL adapted+proto, context + A (IEMOCAP Acc.)", "70.98", "-", "69.99", "Tables 5 / 11"],
 ["ProCL adapted+proto, context + A (MELD W-F1)", "65.87", "63.99", "63.99", "Tables 5 / 11"],
 ["ProCL adapted+proto, context + A/V (IEMOCAP W-F1)", "70.57", "70.14", "70.14", "Tables 5 / 11"],
 ["ProCL adapted+proto, context + A/V (MELD W-F1)", "63.03", "64.58", "64.58", "Tables 5 / 11"],
 ["ProCL head only (frozen), context + A/V (IEM. W-F1)", "66.73", "67.63", "67.63", "Tables 5 / 11"],
 ["ProCL head only (frozen), context + A/V (MELD W-F1)", "63.23", "62.15", "62.15", "Tables 5 / 11"],
]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(two)], [66*mm, 20*mm, 20*mm, 22*mm, 24*mm],
           align={1:"RIGHT",2:"RIGHT",3:"RIGHT"}),
      Spacer(1,2*mm),
      P("Appendix Table 9's &ldquo;Full ProCL&rdquo; row (70.36 / 70.14 / 69.10) is the same configuration as "
        "Table 7's last learning-axis row (70.55 / 70.57) and as Table 11's last row (70.14). "
        "Table 9 and Table 11 agree with each other and with the repository; Table 7 does not.", BODY)]

S += [P("4.2&nbsp;&nbsp;Table 8 contradicts Table 7, and Section 5.3's prose follows Table 7", H3),
      P("Table 8 says its deltas are &ldquo;&Delta;W-F1 of the seed-42 runs&rdquo; for the comparisons of Table 7. "
        "But the deltas Table 8 prints cannot be obtained from Table 7's own columns &ndash; they are obtained from "
        "the repository's runs, exactly. The Section 5.3 prose then quotes the <i>Table 7</i> arithmetic, so the "
        "paper states both versions a paragraph apart.", BODY)]
cmp3 = [["Comparison (IEMOCAP)", "From Table 7's columns", "Table 8 prints", "Repository", "Sec 5.3 prose says"],
 ["prototypes vs head only", "67.50 - 66.73 = +0.77", "-1.39 (p=0.027, sig.)", "-1.39", "&ldquo;prototypes &hellip; add 0.77 W-F1&rdquo;"],
 ["adaptation vs head only", "67.74 - 66.73 = +1.01", "+0.24 (p=0.738, n.s.)", "+0.24", "&ldquo;LoRA &hellip; adds 1.01&rdquo;"],
 ["adapt + proto vs head only", "70.57 - 66.73 = +3.84", "+2.51 (p=0.021, sig.)", "+2.51", "&ldquo;together they add 3.84&rdquo;"],
 ["context vs target only", "68.94 - 55.67 = +13.27", "+13.21", "+13.21", "&ldquo;Context adds 13.27&rdquo;"],
 ["context + audio vs context", "70.85 - 68.94 = +1.91", "+2.41", "+2.41", "&ldquo;audio a further 1.91&rdquo;"],
]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(cmp3)], [40*mm, 38*mm, 32*mm, 18*mm, 44*mm]),
      Spacer(1,2*mm),
      P("The sign of a headline claim changes between the two: on Table 7's arithmetic prototypes alone "
        "<b>help</b> by 0.77; on Table 8's they <b>hurt</b> by 1.39 and significantly so. The same split "
        "reaches the MELD side (context gain +3.60 in the prose, +2.66 in Table 8) and the conclusion, "
        "which reports &ldquo;70.98 accuracy and 70.85 W-F1&rdquo; where the repository gives 69.99 / 69.94.", BODY),
      P("<b>Which set is right?</b> The repository's. Its 28 ProCL runs each ship their per-utterance "
        "predictions and references, and accuracy, weighted F1 and macro F1 recompute from those arrays to "
        "the stored value for all 28 &ndash; the numbers are self-certifying. Tables 5, 8, 9, 10, 11, 13 and 16 "
        "all sit on that same set. Tables 4 and 7 are the outliers, and Table 3 is a third set again.", BODY)]

S += [P("4.3&nbsp;&nbsp;Where the second set comes from", H3),
      P("Tables 3, 4 and 7 reproduce the values of an <b>earlier submission</b> of this work, carried into "
        "this appendix unchanged, while Tables 5, 8, 9, 10, 11, 13 and 16 were regenerated from the current "
        "campaign. The earlier round's results document listed each submitted value beside a fresh five-seed "
        "re-run of the same configuration, and its submitted column matches this appendix exactly:", BODY)]
prov = [["Appendix table", "Values identical to the earlier submission's column"],
        ["Table 7", "27 / 27"],
        ["Table 3", "8 / 8"],
        ["Table 4 (rows traceable to that document)", "6 / 6"]]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(prov)], [74*mm, 68*mm]), Spacer(1,2*mm),
      P("A different random seed was ruled out directly: across all five seeds of the campaign (42&ndash;46) "
        "<b>no seed reproduces any row</b> of Tables 3, 4 or 7, and the closest seed changes from row to row. "
        "Table 4's <i>frozen</i> rows are not in that document either, so they come from the earlier "
        "submission's own table, which is not in this repository. This is why no artifact here can be made to "
        "agree with those three tables: the runs behind them are not part of this campaign and were "
        "superseded by it.", BODY)]

S += [P("4.4&nbsp;&nbsp;One claim the earlier round had already revised", H3),
      P("That same document singled out the row this appendix still uses as its headline. Its note reads, in "
        "substance: the submitted &ldquo;ProCL: adapted + prototypes&rdquo; pair (70.98 / 70.85) was the "
        "<i>context + audio</i> row; over five seeds context + audio falls to <b>69.61 &plusmn; 1.33</b> W-F1, "
        "<i>below</i> SPCL-CL-ERC's 69.74, while context + audio + visual holds at <b>70.13 &plusmn; 0.74</b> "
        "and clears all five discriminative baselines. Its conclusion was to make context + A/V the headline "
        "instead. The current appendix keeps context + audio and its margin:", BODY)]
marg = [["Source for ProCL ctx+A, IEMOCAP W-F1", "Value", "vs SPCL-CL-ERC 69.74"],
        ["as printed in Tables 4 / 7", "70.85", "+1.11"],
        ["this repository, seed 42", "69.94", "+0.20"],
        ["five-seed mean (earlier round's re-run)", "69.61 \u00b1 1.33", "-0.13"]]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(marg)], [66*mm, 30*mm, 38*mm],
           align={1:"RIGHT",2:"RIGHT"}), Spacer(1,2*mm),
      P("Section 5.1 and the conclusion both state the +1.11. Nothing in this repository supports it, and the "
        "five-seed figure reverses its sign.", BODY)]

S += [P("4.5&nbsp;&nbsp;The corrected claim, on context + A/V", H3),
      P("Rebuilt on context + audio + visual &ndash; the row the earlier round concluded should be the "
        "headline &ndash; every figure is one this repository supports. All eight are machine-checked "
        "(section <tt>S5.1-fix</tt> of the verdict table, 8/8).", BODY)]
fix = [["Quantity", "As printed (ctx + A)", "Corrected (ctx + A/V)"],
 ["IEMOCAP accuracy", "70.98", "70.36"],
 ["IEMOCAP W-F1", "70.85", "70.14"],
 ["margin over SPCL-CL-ERC (69.74), W-F1", "+1.11", "+0.40"],
 ["margin over CBERL (69.36), accuracy", "+1.62", "+1.00"],
 ["shortfall vs PRC-Emo, accuracy", "0.05", "0.67"],
 ["shortfall vs PRC-Emo, W-F1", "1.10", "1.81"],
 ["MELD shortfall vs PRC-Emo, W-F1", "4.57", "5.86"],
 ["MELD shortfall vs SPCL-CL-ERC, W-F1", "1.38", "2.67"],
]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(fix)], [74*mm, 34*mm, 34*mm],
           align={1:"RIGHT",2:"RIGHT"}), Spacer(1,2*mm),
      P("The margin shrinks but becomes a claim that survives repetition: ctx + A/V is 70.13 &plusmn; 0.74 "
        "W-F1 over five seeds, so +0.40 at seed 42 and +0.39 at the five-seed mean agree. The printed "
        "ctx + A row does the opposite &ndash; +1.11 at its own value, +0.20 on this repository's artifact, "
        "&minus;0.13 across five seeds.", BODY),
      P("<b>One sentence inverts and needs rewriting, not renumbering.</b> Section 5.1 also states that on "
        "MELD adapted ProCL &ldquo;exceeds every frozen variant in W-F1 (65.87 vs. at most 64.41)&rdquo;. On "
        "ctx + A/V adapted reaches <b>64.58</b> against a best frozen variant of <b>64.71</b>, so that half "
        "is no longer true; the accuracy half still holds (63.49 vs up to 66.44). <tt>AUDIT.md</tt> carries "
        "the replacement sentences for both passages.", BODY),
      P("Not applied to the paper: it is not in this repository and its LaTeX source is not available here. "
        "Switching the headline row also means Table 4's last row should become the context + A/V "
        "configuration, or the text should cite Table 11, which already carries 70.14 / 64.58 from the "
        "current campaign.", NOTE)]

S += [PageBreak()]

# ---- part 5: numbering
S += [P("5&nbsp;&nbsp;Table numbering", H2),
      P("The appendix and the main submission number their tables differently, and "
        "<tt>PAPER_ARTIFACTS.md</tt> carries a map between them. Checked row by row against "
        "PAKDD_Final.pdf, <b>every mapping it states is correct</b>. It is, however, incomplete: it covers "
        "8 of the appendix's 16 tables, and the scope line above it under-claims what the repository backs.", BODY)]
nmap = [["Appendix (PAKDD_All_Results)", "Main paper (PAKDD_Final)", "In PAPER_ARTIFACTS.md?", "Repo backs it?"],
 ["T1 prompt modifications", "- (prose)", "no", "n/a - not numeric"],
 ["T2 dataset statistics", "- (prose)", "no", "test counts only"],
 ["T3 generative ERC results", "Table 1", "no", "runs present, values differ"],
 ["T4 ProCL vs discriminative", "Table 2", "no", "runs present, values differ"],
 ["T5 published systems", "Table 3", "yes - correct", "yes, exactly"],
 ["T6 input-swap control", "Table 4", "yes - correct", "yes, exactly"],
 ["T7 two-axis ablation", "Table 5", "no", "runs present, values differ"],
 ["T8 McNemar tests", "Sec 5.3 text", "yes - correct", "yes, exactly"],
 ["T9 component ablation", "Table 6", "yes - correct", "yes, exactly"],
 ["T10 per-class metrics", "Table 7", "yes - correct", "yes, exactly"],
 ["T11 weighted / macro F1", "Sec 5.4 text", "yes - correct", "yes, exactly"],
 ["T12 MELD dialogue 1187", "Table 8", "yes - correct", "yes - 6/6 utterances"],
 ["T13 cohort analysis", "Sec 5.6 text", "as a claim, not in the map", "yes, exactly"],
 ["T14 five-seed wins", "Table 9", "yes - correct", "yes - 8/8 examples"],
 ["T15 IEMOCAP dialogue", "Sec 5.6 text", "as a claim, not in the map", "yes - 9/9 rows"],
 ["T16 channel gains", "Sec 5.6 text", "yes - correct", "yes, exactly"],
]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(nmap)], [54*mm, 34*mm, 44*mm, 44*mm]),
      Spacer(1,3*mm),
      P("<b>The scope line was wrong.</b> <tt>PAPER_ARTIFACTS.md</tt> opened by limiting itself to "
        "&ldquo;Tables 5, 6, 8, 9, 10 and 11 &hellip; plus the qualitative and error analysis&rdquo;. "
        "In fact the repository also reproduces Tables 12, 13, 14, 15 and 16 exactly, and holds the runs "
        "behind Tables 3, 4 and 7. Section 7 records the correction.", BODY)]

# ---- part 6: licensing
S += [P("6&nbsp;&nbsp;A licensing exposure found while checking", H2),
      P("This was not part of the question, but it is the most consequential thing the audit turned up and "
        "the repository is public.", BODY),
      P("<tt>data/README.md</tt> states, in bold: <i>&ldquo;No file carrying an IEMOCAP transcript is published "
        "here.&rdquo;</i> <tt>PAPER_ARTIFACTS.md</tt> repeats it. IEMOCAP is licensed individually by USC SAIL "
        "and is not redistributable, so this is a licensing commitment, not a size decision. "
        "<b>Six committed files contradict it</b> by carrying IEMOCAP utterance text verbatim:", BODY)]
lic = [["File", "Unique IEMOCAP utterance strings"],
 ["qualitative/outputs/wins/examples.json", "628"],
 ["results/summary/qualitative_examples.json", "595"],
 ["qualitative/outputs/wins_seed42_43_44_45_46/examples.json", "231"],
 ["error_analysis/outputs/modality_error_analysis.json", "59"],
 ["results/summary/modality_error_analysis.json (duplicate)", "59"],
 ["qualitative/outputs/dialogue_tables.json", "9"],
]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(lic)], [96*mm, 46*mm], align={1:"RIGHT"}),
      Spacer(1,2*mm),
      P("The same text is also visible in the committed <tt>EXAMPLES.md</tt> files and is quoted in the paper "
        "itself (Tables 14 and 15 print IEMOCAP lines). Quoting a handful of utterances in a paper is normal "
        "scholarly use; shipping several hundred as data in a public repository is the thing the README promises "
        "not to do. <b>This needs a decision from the authors</b> &ndash; it was left as found, because removing the "
        "text would break the reproduction of Tables 14 and 15, and that trade-off is not the auditor's to make. "
        "The options are to redact the <tt>text</tt> fields and accept that those two tables become uncheckable, "
        "to keep them and soften the README's claim, or to make the repository private.", BODY)]

# ---- part 7: changes
S += [P("7&nbsp;&nbsp;What was changed in the repository", H2),
      P("The repository's <i>numbers</i> were not touched: no result file, prediction array or output was edited, "
        "because the artifacts are the evidence. What changed is the documentation that described them "
        "incorrectly, plus the addition of this audit so any reader can re-run it.", BODY)]
chg = [["Change", "Why"],
 ["<tt>scripts/verify_paper_tables.py</tt> (new)", "re-checks all 370 appendix values against the artifacts and prints the table above; no GPU, no withheld data"],
 ["<tt>audit/make_consistency_pdf.py</tt> + <tt>audit/outputs/</tt> (new)", "regenerates this report from that script's JSON"],
 ["<tt>PAPER_ARTIFACTS.md</tt> - scope line corrected", "it claimed Tables 5, 6, 8, 9, 10, 11; it actually backs Tables 12-16 exactly too"],
 ["<tt>PAPER_ARTIFACTS.md</tt> - numbering map completed", "all 16 appendix tables now mapped to the main paper, not 8"],
 ["<tt>PAPER_ARTIFACTS.md</tt> - 'What was verified' rewritten", f"it claimed '68 of the 68 values in Tables 6, 8, 9 and 11 reproduce'; the real figure is {NCHK} checks, {OK} reproducing, and three tables that do not"],
 ["<tt>PAPER_ARTIFACTS.md</tt> - Tables 3, 4, 7 and Fig. 2 documented", "a reader following the map to those runs would otherwise hit the discrepancy with no warning"],
 ["<tt>AUDIT.md</tt> (new)", "the same findings in Markdown, so they are readable on the repository front page"],
]
S += [grid([[Paragraph(x, CELLB) if i==0 else Paragraph(x, CELL) for x in row]
            for i,row in enumerate(chg)], [62*mm, 80*mm]),
      Spacer(1,3*mm),
      P("<b>Not changed, deliberately:</b> the three tables' values in the paper (that is the authors' call, and "
        "the paper is not in this repository); the IEMOCAP text fields (section 6); the duplicated summary files "
        "(harmless, and something may read them).", BODY)]

S += [Spacer(1,4*mm),
      P("Reproduce this report: <tt>python scripts/verify_paper_tables.py --json audit/outputs/consistency_report.json "
        "&amp;&amp; python audit/make_consistency_pdf.py</tt>", NOTE)]

doc.build(S)
print(f"wrote {OUT}")
