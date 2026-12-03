#!/usr/bin/env python3
"""One PDF holding every result computed on seed 42 alone.

Nothing here is averaged. The main result tables are taken VERBATIM from
scripts/aggregate_results.py run with --seeds 42, rendered as monospace blocks,
so the numbers in this document are the aggregator's own output rather than a
re-derivation that could drift from it. The baseline, cohort, error-analysis and
per-dialogue sections are typeset from the matching seed-42 artefacts.

A single seed changes which statistics are meaningful:
  * a paired t-test over seeds has no meaning at n=1, so none is shown;
  * exact McNemar on paired per-utterance predictions IS a within-seed test and
    is the significance reported throughout;
  * "unanimous over seeds" collapses to "correct on seed 42", which is a much
    weaker claim, and the text says so wherever it is used.

Inputs (all produced with PROCL_SEEDS=42 / --seeds 42):
    qualitative/outputs/summary_seed42.txt
    qualitative/outputs/cohort_baselines_seed42.json
    error_analysis/outputs/modality_disturbance_seed42.json
    qualitative/outputs/dialogue_tables_seed42.json
    baselines/{spcl,emoberta}/results/*__seed42.json
"""
import json
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, PageTemplate,
                                Paragraph, Preformatted, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "qualitative/outputs/ProCL_Seed42_All_Results.pdf"
SEED = 42
BLUE = "#1457d1"

PUBLISHED = {("spcl", "iemocap"): 69.74, ("spcl", "meld"): 67.25,
             ("emoberta", "iemocap"): 68.57, ("emoberta", "meld"): 64.55}
BNAME = {"spcl": "SPCL-CL-ERC", "emoberta": "EmoBERTa"}


def esc(t):
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load(name, required=True):
    """Find an artefact in whichever folder owns it (qualitative/ or error_analysis/)."""
    for d in ("qualitative/outputs", "error_analysis/outputs"):
        p = ROOT / d / name
        if p.exists():
            break
    else:
        if required:
            sys.exit(f"missing input {p}\nRun the seed-42 pipeline first (see README).")
        return None
    return json.loads(p.read_text()) if p.suffix == ".json" else p.read_text()


def baseline_rows():
    """Seed-42 weighted F1 for each reproduced baseline, beside its published figure."""
    rows = []
    for key, d in (("spcl", ROOT / "baselines/spcl/results"),
                   ("emoberta", ROOT / "baselines/emoberta/results")):
        for ds in ("iemocap", "meld"):
            f = d / f"{key}__{ds}__seed{SEED}.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            rows.append({"system": BNAME[key], "dataset": ds,
                         "wf1": 100 * j["metrics"]["weighted_f1"],
                         "n": j["n"], "published": PUBLISHED[(key, ds)]})
    return rows


def main():
    txt = load("summary_seed42.txt")
    cbj = load(f"cohort_baselines_seed{SEED}.json", required=False)
    mdj = load(f"modality_disturbance_seed{SEED}.json", required=False)
    dtj = load(f"dialogue_tables_seed{SEED}.json", required=False)

    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1x", parent=ss["Heading1"], fontSize=12.5, spaceAfter=4,
                        spaceBefore=8, textColor=colors.black)
    body = ParagraphStyle("bodyx", parent=ss["BodyText"], fontSize=8.4, leading=10.8)
    small = ParagraphStyle("smallx", parent=body, fontSize=7.4, leading=9.3,
                           textColor=colors.HexColor("#444444"))
    tiny = ParagraphStyle("tinyx", parent=small, fontSize=6.3, leading=7.7)
    mono = ParagraphStyle("monox", parent=ss["Code"], fontSize=5.9, leading=7.0,
                          textColor=colors.HexColor("#111111"))

    doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
                          topMargin=15 * mm, bottomMargin=15 * mm,
                          title=f"ProCL: all results on seed {SEED}")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="n")

    def footer(cv, d):
        cv.setFont("Helvetica", 7)
        cv.setFillColor(colors.HexColor("#666666"))
        cv.drawRightString(A4[0] - 14 * mm, 9 * mm,
                           f"ProCL - all results on seed {SEED} - page {d.page}")
    doc.addPageTemplates([PageTemplate(id="n", frames=[frame], onPage=footer)])

    F = []
    F.append(Paragraph(f"ProCL: all results on seed {SEED}", h1))
    F.append(Paragraph(
        f"Every number in this document comes from seed {SEED} alone. Nothing is averaged over "
        "seeds and no error bars are shown, because there is only one run per configuration here. "
        "The five-seed versions of these tables live in the other reports and should be preferred "
        "for any claim about reliability; this document exists to show what a single seed says.",
        body))
    F.append(Spacer(1, 3))
    F.append(Paragraph(
        "<b>Which statistics still apply.</b> A paired t-test across seeds is undefined at n=1, so "
        "none appears below. Exact McNemar on paired per-utterance predictions is a within-seed "
        "test and is the significance reported throughout. Where the five-seed analyses used "
        "“correct on all five seeds” to screen out lucky runs, that screen collapses here "
        "to “correct on seed 42”, which is a materially weaker claim; the affected "
        "sections say so in place.", small))
    F.append(Spacer(1, 3))
    F.append(Paragraph(
        "<b>Main tables are verbatim.</b> The aggregate tables that follow are the output of "
        f"scripts/aggregate_results.py --seeds {SEED}, reproduced as-is rather than retyped, so "
        "they cannot drift from the aggregator. The n column is 1 in every row by construction.",
        small))

    # ---- verbatim aggregator output, split into its own sections ----------
    blocks, cur = [], []
    for line in (txt or "").splitlines():
        if set(line.strip()) == {"="} and len(line.strip()) > 20:
            if cur and any(x.strip() for x in cur):
                blocks.append(cur)
            cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append(cur)
    for b in blocks:
        chunk = "\n".join(b).strip("\n")
        if not chunk.strip():
            continue
        title = b[0].strip() if b and b[0].strip() else "Results"
        F.append(Paragraph(esc(title), h1))
        rest = "\n".join(b[1:]).strip("\n")
        if rest.strip():
            F.append(Preformatted(rest.replace("\t", "    "), mono))
        F.append(Spacer(1, 3))

    # ---- reproduced baselines --------------------------------------------
    br = baseline_rows()
    if br:
        F.append(Paragraph("Reproduced discriminative baselines, seed 42", h1))
        F.append(Paragraph(
            "Both baselines were rerun on our split so that predictions can be compared utterance "
            "by utterance. They are reproductions, not the published systems: SPCL-CL-ERC runs one "
            "fixed hyperparameter configuration where the authors grid-searched per seed, while "
            "EmoBERTa uses the authors' own tuned learning rate for the past-only configuration we "
            "run. <b>Cite the published column in any results table, never the reproduced one.</b>",
            small))
        data = [[Paragraph(f"<b>{h}</b>", tiny) for h in
                 ("system", "dataset", "W-F1 (seed 42, reproduced)", "published", "n")]]
        for r in br:
            data.append([Paragraph(r["system"], tiny), Paragraph(r["dataset"].upper(), tiny),
                         Paragraph(f"{r['wf1']:.2f}", tiny),
                         Paragraph(f"{r['published']:.2f}", tiny),
                         Paragraph(str(r["n"]), tiny)])
        t = Table(data, colWidths=[34 * mm, 24 * mm, 48 * mm, 24 * mm, 16 * mm])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#999999")),
            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fa")])]))
        F.append(Spacer(1, 2)); F.append(t); F.append(Spacer(1, 4))

    # ---- cohort analysis --------------------------------------------------
    if cbj:
        comps = cbj[list(cbj)[0]]["comparators"]
        short = {"gen": "generative", "spcl": "SPCL", "emoberta": "EmoBERTa"}
        F.append(Paragraph("Cohort analysis, seed 42", h1))
        F.append(Paragraph(
            "Accuracy within each dialogue cohort for ProCL and each comparator, on seed 42. The "
            "<i>excess</i> statistic and the seed-level t-test of the five-seed report are omitted: "
            "both need a distribution over seeds. What remains is the raw within-cohort gap and "
            "exact McNemar on the paired predictions, which is valid within a single run.", small))
        for ds, d in cbj.items():
            o = d["overall"]
            F.append(Paragraph(
                f"<b>{ds.upper()}</b> &mdash; {d['n_analysed']} comparable utterances: "
                f"ProCL {o['procl']:.1f}, "
                + ", ".join(f"{short[c]} {o[c]:.1f}" for c in comps) + ".", small))
            hdr = ["cohort", "n", "ProCL"] + [short[c] for c in comps]
            hdr += [x for c in comps for x in (f"d {short[c][:4]}", "McNemar p")]
            data = [[Paragraph(f"<b>{h}</b>", tiny) for h in hdr]]
            for nm, c in d["cohorts"].items():
                cells = [Paragraph(nm, tiny), Paragraph(str(c["n"]), tiny),
                         Paragraph(f"{c['procl']:.1f}", tiny)]
                cells += [Paragraph(f"{c[k]['acc']:.1f}", tiny) for k in comps]
                for k in comps:
                    pv = (c[k]["mcnemar"] or [None])[0]
                    cells += [Paragraph(f"{c[k]['delta']:+.2f}", tiny),
                              Paragraph(("-" if pv is None else
                                         (f"<b>{pv:.4f}</b>" if pv < 0.05 else f"{pv:.4f}")), tiny)]
                data.append(cells)
            w = [32 * mm, 7 * mm, 11 * mm] + [11 * mm] * len(comps) + [11 * mm, 15 * mm] * len(comps)
            t = Table(data, colWidths=w)
            t.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#999999")),
                ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fa")])]))
            F.append(Spacer(1, 2)); F.append(t); F.append(Spacer(1, 4))

        missing = [d for d in ("iemocap", "meld") if d not in cbj]
        if missing:
            F.append(Paragraph(
                "<b>Not covered above: " + ", ".join(m.upper() for m in missing) +
                ".</b> A comparator's runs for that dataset had not finished when this "
                "document was built, and the cohort table is only reported with the full "
                "comparator set rather than a partial one. Rerun "
                "<i>PROCL_SEEDS=42 cohort_baselines.py</i> and rebuild once they have.", small))
            F.append(Spacer(1, 4))

    # ---- error analysis ---------------------------------------------------
    if mdj:
        F.append(Paragraph("Error analysis: where adding audio or video disturbs the "
                           "prediction, seed 42", h1))
        F.append(Paragraph(
            "Relative to the context-only run on the same seed, a <i>win</i> is an utterance the "
            "channel fixes and a <i>loss</i> is one it breaks. On one seed these counts cannot "
            "separate a misleading cue from an unlucky run, so the sign test on wins against "
            "losses is the only significance available and the five-seed report should be "
            "preferred for any claim that a channel is harmful.", small))
        for ds, d in mdj.items():
            F.append(Paragraph(f"<b>{ds.upper()}</b> &mdash; n={d['n']}", small))
            hdr = ["channel added", "wins", "losses", "net", "sign test p",
                   "broken on seed 42", "fixed on seed 42"]
            data = [[Paragraph(f"<b>{h}</b>", tiny) for h in hdr]]
            for cname, c in d["channels"].items():
                data.append([
                    Paragraph(cname, tiny),
                    Paragraph(str(c["wins"][0]), tiny),
                    Paragraph(str(c["losses"][0]), tiny),
                    Paragraph(f"{c['nets'][0]:+d}", tiny),
                    Paragraph(f"{c['sign_test_p']:.4f}", tiny),
                    Paragraph(str(c.get("unanimous_broken", "-")), tiny),
                    Paragraph(str(c.get("unanimous_fixed", "-")), tiny)])
            t = Table(data, colWidths=[30 * mm, 18 * mm, 18 * mm, 16 * mm, 22 * mm,
                                       28 * mm, 26 * mm])
            t.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#999999")),
                ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fa")])]))
            F.append(Spacer(1, 2)); F.append(t)
            for cname, c in d["channels"].items():
                bits = []
                ar = c.get("arousal")
                if ar:
                    bits.append(f"the new label overshoots on arousal in {ar['up']} of "
                                f"{ar['up'] + ar['down'] + ar['same']} broken rows, against "
                                f"{ar['context_error_escalation_share']:.0f}% for the context "
                                f"run's own errors")
                if c.get("top_au_articulation_share") is not None:
                    bits.append(f"the strongest facial unit is one speech itself produces on "
                                f"{c['top_au_articulation_share']:.0f}% of broken rows against a "
                                f"corpus rate of {c['top_au_articulation_base']:.0f}%")
                if c.get("prosody_over"):
                    bits.append("over-represented prosody: " + ", ".join(
                        f"<i>{esc(x['phrase'])}</i> ({x['delta_vs_corpus']:+.0f} pts)"
                        for x in c["prosody_over"][:3]))
                if c.get("transitions"):
                    bits.append("corruptions: " + ", ".join(
                        f"{esc(k)} ({v})" for k, v in c["transitions"][:4]))
                if bits:
                    F.append(Paragraph(f"<b>{esc(cname)}.</b> " + "; ".join(bits) + ".", tiny))
            fu = d.get("fusion", {})
            if fu:
                F.append(Paragraph(
                    f"<b>Fusion.</b> On seed 42 fusing both channels repairs "
                    f"{fu['per_seed_repair'][0]} rows where each channel alone was wrong and "
                    f"breaks {fu['per_seed_harm'][0]} where each alone was right.", tiny))
            ex = d.get("examples", {})
            for cname, rows_ in ex.items():
                for r in rows_[:2]:
                    F.append(Paragraph(
                        f"<i>{esc(cname)}</i> &nbsp; <b>{esc(r['speaker'])}:</b> "
                        f"&ldquo;{esc(r['text'][:150])}&rdquo; &nbsp; gold "
                        f"<font color='{BLUE}'>{r['gold']}</font>, with the channel "
                        f"<b>{esc(r['channel_prediction'])}</b>", tiny))
            F.append(Spacer(1, 4))

    # ---- per-dialogue prediction tables -----------------------------------
    if dtj:
        import importlib.util
        _d = importlib.util.spec_from_file_location("dt", ROOT / "qualitative/dialogue_table.py")
        dt = importlib.util.module_from_spec(_d); _d.loader.exec_module(dt)
        F.append(Paragraph("Per-utterance predictions on one dialogue, seed 42", h1))
        F.append(Paragraph(
            "In the shape of Table 10 of the paper, with a column per system instead of per input "
            "composition. Bold marks a correct prediction. On a single seed the dialogue is chosen "
            "by seed-42 agreement alone, so it illustrates rather than establishes the pattern.",
            small))
        for ds, t in dtj.items():
            F.append(Paragraph(f"<b>{ds.upper()}</b> &mdash; dialogue "
                               f"{esc(str(t['dialogue']))}", small))
            hdr = ["utterance", "gold"] + [dt.LABEL[x] for x in dt.SYSTEMS]
            data = [[Paragraph(f"<b>{esc(h)}</b>", tiny) for h in hdr]]
            spans = []
            for r in t["rows"]:
                cells = [Paragraph(f"<i>u{r['utt']}</i> <b>{esc(r['speaker'])}:</b> "
                                   f"&ldquo;{esc(r['text'])}&rdquo;", tiny),
                         Paragraph(f"<font color='{BLUE}'>{r['gold']}</font>", tiny)]
                for sy in dt.SYSTEMS:
                    c = r["systems"][sy]
                    lab = esc(c["label"] or "-")
                    cells.append(Paragraph(f"<b>{lab}</b>" if c["all_correct"] else lab, tiny))
                data.append(cells)
                cue = []
                if r["audio"]:
                    cue.append(f"<i>A:</i> {esc(r['audio'])}")
                if r["visual"]:
                    cue.append(f"<i>V:</i> {esc(r['visual'])}")
                if cue:
                    spans.append(len(data))
                    data.append([Paragraph(" &nbsp;&middot;&nbsp; ".join(cue), tiny)]
                                + [Paragraph("", tiny)] * (len(hdr) - 1))
            w = [66 * mm, 14 * mm] + [(doc.width - 80 * mm) / len(dt.SYSTEMS)] * len(dt.SYSTEMS)
            style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
                     ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#999999")),
                     ("LEFTPADDING", (0, 0), (-1, -1), 2),
                     ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                     ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                     ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
            for row in spans:
                style += [("SPAN", (0, row), (-1, row)),
                          ("TEXTCOLOR", (0, row), (-1, row), colors.HexColor("#666666")),
                          ("BACKGROUND", (0, row), (-1, row), colors.HexColor("#f7f7f9"))]
            tb = Table(data, colWidths=w)
            tb.setStyle(TableStyle(style))
            F.append(Spacer(1, 2)); F.append(tb); F.append(Spacer(1, 4))

        missing = [d for d in ("iemocap", "meld") if d not in dtj]
        if missing:
            F.append(Paragraph(
                "<b>Not covered above: " + ", ".join(m.upper() for m in missing) +
                ".</b> Same reason as the cohort section: a comparator's runs for that "
                "dataset were still outstanding at build time.", small))

    doc.build(F)
    print(f"wrote {OUT.relative_to(ROOT) if ROOT in OUT.parents else OUT}")


if __name__ == "__main__":
    main()
