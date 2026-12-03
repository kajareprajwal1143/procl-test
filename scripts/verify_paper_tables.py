#!/usr/bin/env python
"""Check every value of the full-results appendix against this repository.

Reads only committed artifacts under results/, error_analysis/outputs/ and
qualitative/outputs/, recomputes each metric from the per-utterance predictions
where they are shipped, and compares the result with the value printed in
Paper/PAKDD_All_Results.pdf (transcribed into PAPER below).

    python scripts/verify_paper_tables.py            # report to stdout
    python scripts/verify_paper_tables.py --json out.json

Exit status is 0 whatever the outcome: the point is the report, and three
appendix tables are known not to reproduce (see PAPER_ARTIFACTS.md).
"""
import argparse, json, os, sys
from collections import Counter, OrderedDict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXACT, ROUND = 0.011, 0.061          # |delta| thresholds for the two verdicts

# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
_cache = {}

def procl(tag):
    """A results/procl run, with acc / W-F1 / Macro-F1 recomputed from scratch."""
    if tag in _cache:
        return _cache[tag]
    d = json.load(open(os.path.join(REPO, "results", "procl", tag + ".json")))
    refs, preds, labs = d["references"], d["predictions"], d["labels"]
    n = len(refs)
    acc = sum(r == p for r, p in zip(refs, preds)) / n * 100
    f1s, sup = [], []
    for c in range(len(labs)):
        tp = sum(r == c and p == c for r, p in zip(refs, preds))
        fp = sum(r != c and p == c for r, p in zip(refs, preds))
        fn = sum(r == c and p != c for r, p in zip(refs, preds))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        sup.append(sum(r == c for r in refs))
    out = {"acc": acc,
           "wf1": sum(f * s for f, s in zip(f1s, sup)) / sum(sup) * 100,
           "mf1": sum(f1s) / len(f1s) * 100,
           "n": n, "labels": labs, "refs": refs, "preds": preds,
           "per_class": d.get("per_class", {})}
    _cache[tag] = out
    return out

def gen(run):
    """A results/generative run: metrics as dumped (no per-utterance predictions)."""
    key = "gen:" + run
    if key in _cache:
        return _cache[key]
    p = os.path.join(REPO, "results", "generative", run, "all_phase_test_results.json")
    m = json.load(open(p))["final_full"]
    out = {"acc": m["test_final_full_accuracy"] * 100,
           "wf1": m["test_final_full_weighted-f1"] * 100,
           "mf1": m["test_final_full_macro-f1"] * 100}
    _cache[key] = out
    return out

def txt(rel):
    return open(os.path.join(REPO, rel)).read()

# --------------------------------------------------------------------------
# the appendix, as printed
# --------------------------------------------------------------------------
# Each check: (table, row, column, printed value, callable -> repo value)
PAPER = []
A = PAPER.append

def add(table, row, col, printed, fn):
    A((table, row, col, printed, fn))

# ---- Table 2: dataset statistics (only the test columns are checkable here)
add("T2", "IEMOCAP", "test utterances", 1623,
    lambda: procl("procl__iemocap__adapted_proto__ctx_aud_vis__seed42")["n"])
add("T2", "MELD", "test utterances", 2610,
    lambda: procl("procl__meld__adapted_proto__ctx_aud_vis__seed42")["n"])

# ---- Table 3: generative ERC results (our rows only)
for row, run, ds, acc, wf1 in [
    ("reproduced text model", "gen__iemocap__text__seed42", "IEMOCAP", 70.55, 70.69),
    ("audio descriptors",     "gen__iemocap__aud__seed42",  "IEMOCAP", 72.27, 72.19),
    ("audio descriptors",     "gen__meld__aud__seed42",     "MELD",    69.27, 68.44),
    ("visual descriptors",    "gen__iemocap__vis__seed42",  "IEMOCAP", 72.70, 72.80),
    ("visual descriptors",    "gen__meld__vis__seed42",     "MELD",    70.28, 69.10),
    ("matched Qwen3, CE",     "gen__meld__text__seed42",    "MELD",    70.50, 69.55),
    ("matched Qwen3, focal",  "t3__gen__meld__focal__seed42","MELD",   69.96, 68.99),
]:
    add("T3", row, f"{ds} Acc.", acc, lambda r=run: gen(r)["acc"])
    add("T3", row, f"{ds} W-F1", wf1, lambda r=run: gen(r)["wf1"])

# ---- Table 4: ProCL vs discriminative systems (our rows only)
for row, tag, ia, iw, ma, mw in [
    ("target, frozen",            "frozen_head__target",        54.41, 53.63, 66.59, 64.41),
    ("context, frozen",           "frozen_head__ctx",           66.61, 65.54, 66.17, 64.34),
    ("context + V, frozen",       "frozen_head__ctx_vis",       65.68, 64.60, 65.59, 63.99),
    ("context + A, frozen",       "frozen_head__ctx_aud",       67.22, 66.74, 65.13, 63.57),
    ("context + A/V, frozen",     "frozen_head__ctx_aud_vis",   67.34, 66.73, 64.79, 63.23),
    ("context + A, adapted+proto","adapted_proto__ctx_aud",     70.98, 70.85, 65.10, 65.87),
]:
    for ds, a, w in (("IEMOCAP", ia, iw), ("MELD", ma, mw)):
        t = f"procl__{ds.lower()}__{tag}__seed42"
        add("T4", row, f"{ds} Acc.", a, lambda x=t: procl(x)["acc"])
        add("T4", row, f"{ds} W-F1", w, lambda x=t: procl(x)["wf1"])

# ---- Table 5: published systems beside ours (our rows, W-F1 only)
for row, kind, tag, iem, meld in [
    ("ProCL, context + audio", "procl", "adapted_proto__ctx_aud",     69.94, 63.99),
    ("ProCL, context + A/V",   "procl", "adapted_proto__ctx_aud_vis", 70.14, 64.58),
    ("Generative + audio",     "gen",   "aud",                        71.50, 68.78),
    ("Generative + A/V",       "gen",   "aud_vis",                    69.57, 68.99),
]:
    for ds, v in (("IEMOCAP", iem), ("MELD", meld)):
        if kind == "procl":
            t = f"procl__{ds.lower()}__{tag}__seed42"
            add("T5", row, f"{ds} W-F1", v, lambda x=t: procl(x)["wf1"])
        else:
            t = f"gen__{ds.lower()}__{tag}__seed42"
            add("T5", row, f"{ds} W-F1", v, lambda x=t: gen(x)["wf1"])

# ---- Table 6: input-swap control (W-F1)
for ds, pr, pf, gr, gf in [("IEMOCAP", 70.45, 69.78, 67.31, 69.57),
                           ("MELD",    64.95, 65.15, 68.29, 68.99)]:
    d = ds.lower()
    add("T6", f"{ds} reduced", "ProCL W-F1", pr,
        lambda x=f"c2__procl__{d}__reduced__seed42": procl(x)["wf1"])
    add("T6", f"{ds} full",    "ProCL W-F1", pf,
        lambda x=f"c2__procl__{d}__full__seed42":    procl(x)["wf1"])
    add("T6", f"{ds} reduced", "Generative W-F1", gr,
        lambda x=f"c2__gen__{d}__reduced__seed42":   gen(x)["wf1"])
    add("T6", f"{ds} full",    "Generative W-F1", gf,
        lambda x=f"gen__{d}__aud_vis__seed42":       gen(x)["wf1"])

# ---- Table 7: two-axis ablation
for row, tag, ia, iw, ma, mw in [
    ("head only",                "frozen_head__ctx_aud_vis",   67.34, 66.73, 64.79, 63.23),
    ("+ prototypes",             "frozen_proto__ctx_aud_vis",  67.47, 67.50, 63.10, 61.32),
    ("+ adaptation",             "adapted__ctx_aud_vis",       67.47, 67.74, 61.65, 63.03),
    ("+ adaptation + prototypes","adapted_proto__ctx_aud_vis", 70.55, 70.57, 61.26, 63.03),
    ("target only",              "adapted_proto__target",      55.45, 55.67, 58.16, 60.40),
    ("context",                  "adapted_proto__ctx",         68.95, 68.94, 62.41, 64.00),
    ("context + visual",         "adapted_proto__ctx_vis",     67.96, 67.80, 62.34, 64.19),
    ("context + audio",          "adapted_proto__ctx_aud",     70.98, 70.85, 65.10, 65.87),
    ("context + audio + visual", "adapted_proto__ctx_aud_vis", 70.55, 70.57, 61.26, 63.03),
]:
    for ds, a, w in (("IEMOCAP", ia, iw), ("MELD", ma, mw)):
        t = f"procl__{ds.lower()}__{tag}__seed42"
        add("T7", row, f"{ds} Acc.", a, lambda x=t: procl(x)["acc"])
        add("T7", row, f"{ds} W-F1", w, lambda x=t: procl(x)["wf1"])

# ---- Table 8: McNemar comparisons, delta W-F1 of the seed-42 runs
for row, lo, hi, idelta, mdelta in [
    ("adaptation vs head only",        "frozen_head__ctx_aud_vis", "adapted__ctx_aud_vis",       +0.24, -0.96),
    ("prototypes vs head only",        "frozen_head__ctx_aud_vis", "frozen_proto__ctx_aud_vis",  -1.39, -1.49),
    ("adapt + proto vs head only",     "frozen_head__ctx_aud_vis", "adapted_proto__ctx_aud_vis", +2.51, +2.43),
    ("context vs target only",         "adapted_proto__target",    "adapted_proto__ctx",        +13.21, +2.66),
    ("context + audio vs context",     "adapted_proto__ctx",       "adapted_proto__ctx_aud",     +2.41, -0.88),
    ("context + visual vs context",    "adapted_proto__ctx",       "adapted_proto__ctx_vis",     +2.48, -0.48),
    ("context + audio vs context + A/V","adapted_proto__ctx_aud_vis","adapted_proto__ctx_aud",   -0.19, -0.60),
]:
    for ds, v in (("IEMOCAP", idelta), ("MELD", mdelta)):
        a = f"procl__{ds.lower()}__{lo}__seed42"
        b = f"procl__{ds.lower()}__{hi}__seed42"
        add("T8", row, f"{ds} dW-F1", v,
            lambda p=a, q=b: procl(q)["wf1"] - procl(p)["wf1"])

# ---- Table 9: component ablation on IEMOCAP
for row, tag, acc, wf1, mf1 in [
    ("full ProCL",        "procl__iemocap__adapted_proto__ctx_aud_vis__seed42", 70.36, 70.14, 69.10),
    ("- supcon loss",     "r3__ablate__iemocap__no_supcon__seed42",             72.15, 72.20, 71.13),
    ("- memory bank",     "r3__ablate__iemocap__no_membank__seed42",            66.91, 66.55, 65.75),
    ("- prototype loss",  "r3__ablate__iemocap__no_proto_loss__seed42",         70.61, 70.35, 69.01),
    ("- fusion (clf only)","r3__ablate__iemocap__mlp_only__seed42",             66.85, 67.19, 66.47),
    ("- fusion (proto only)","r3__ablate__iemocap__proto_only__seed42",         67.10, 67.26, 66.36),
]:
    add("T9", row, "Acc.",     acc, lambda x=tag: procl(x)["acc"])
    add("T9", row, "W-F1",     wf1, lambda x=tag: procl(x)["wf1"])
    add("T9", row, "Macro-F1", mf1, lambda x=tag: procl(x)["mf1"])

# ---- Table 10: per-class F1 / precision / recall
T10 = {
 "iemocap": [("happy",144,52.2,51.7,52.8), ("sad",245,82.4,77.4,88.2),
             ("neutral",384,70.6,71.5,69.8), ("angry",170,68.6,57.9,84.1),
             ("excited",299,76.7,78.1,75.3), ("frustrated",381,64.1,74.6,56.2)],
 "meld":    [("neutral",1256,76.3,83.1,70.6), ("surprise",281,59.0,54.2,64.8),
             ("fear",50,16.9,14.7,20.0), ("sadness",208,44.9,37.8,55.3),
             ("joy",402,64.2,61.7,66.9), ("disgust",68,32.1,27.0,39.7),
             ("anger",345,51.9,56.0,48.4)],
}
for ds, rows in T10.items():
    tag = f"procl__{ds}__adapted_proto__ctx_aud_vis__seed42"
    for cls, n, f1, pr, rc in rows:
        add("T10", f"{ds}/{cls}", "n", n,
            lambda x=tag, c=cls: procl(x)["per_class"][c]["support"])
        add("T10", f"{ds}/{cls}", "F1", f1,
            lambda x=tag, c=cls: procl(x)["per_class"][c]["f1"] * 100)
        add("T10", f"{ds}/{cls}", "Prec.", pr,
            lambda x=tag, c=cls: procl(x)["per_class"][c]["precision"] * 100)
        add("T10", f"{ds}/{cls}", "Rec.", rc,
            lambda x=tag, c=cls: procl(x)["per_class"][c]["recall"] * 100)

# ---- Table 11: weighted and macro F1 of the main configurations
for row, kind, tag, iw, im, mw, mm in [
    ("generative, text only",   "gen",  "text",    70.27, 69.63, 69.61, 55.12),
    ("generative, audio",       "gen",  "aud",     71.50, 70.89, 68.78, 54.72),
    ("generative, visual",      "gen",  "vis",     70.79, 70.07, 69.36, 55.42),
    ("generative, A/V",         "gen",  "aud_vis", 69.57, 69.13, 68.99, 54.11),
    ("ProCL head only, ctx+A/V","procl","frozen_head__ctx_aud_vis",   67.63, 65.87, 62.15, 47.00),
    ("ProCL ad+proto, ctx+A",   "procl","adapted_proto__ctx_aud",     69.94, 68.81, 63.99, 50.93),
    ("ProCL ad+proto, ctx+A/V", "procl","adapted_proto__ctx_aud_vis", 70.14, 69.10, 64.58, 49.36),
]:
    for ds, w, m in (("IEMOCAP", iw, im), ("MELD", mw, mm)):
        d = ds.lower()
        t = (f"gen__{d}__{tag}__seed42" if kind == "gen"
             else f"procl__{d}__{tag}__seed42")
        f = (lambda x=t: gen(x)) if kind == "gen" else (lambda x=t: procl(x))
        add("T11", row, f"{ds} W-F1",     w, lambda g=f: g()["wf1"])
        add("T11", row, f"{ds} Macro-F1", m, lambda g=f: g()["mf1"])

# ---- Table 13: cohort accuracies and paired differences
def cohort_table():
    key = "cohort"
    if key in _cache:
        return _cache[key]
    out, ds = {}, None
    for line in txt("qualitative/outputs/cohort_baselines.txt").splitlines():
        s = line.strip()
        if s.startswith("IEMOCAP ") and " ProCL " in s: ds = "IEMOCAP"
        elif s.startswith("MELD ") and " ProCL " in s:  ds = "MELD"
        if s.startswith("all utterances (n="):
            n = int(s.split("n=")[1].split(")")[0]); p = float(s.split("ProCL")[1].split()[0])
            out[(ds, "all comparable utterances")] = {"n": n, "procl": p}
        if s.startswith("overall gap:"):
            g = out[(ds, "all comparable utterances")]
            g["dgen"]  = float(s.split("d(generative)")[1].split()[0])
            g["dspcl"] = float(s.split("d(SPCL-CL-ERC)")[1].split()[0])
        parts = s.split()
        if len(parts) > 14 and parts[0] not in ("cohort",) and "+/-" not in s:
            # "<name...> n procl gen spcl emob dgen excess p McN dspcl ..."
            nums = [i for i, t in enumerate(parts) if t.replace(".", "").isdigit()]
            if nums and nums[0] > 0:
                i = nums[0]
                name = " ".join(parts[:i])
                try:
                    out[(ds, name)] = {"n": int(parts[i]), "procl": float(parts[i+1]),
                                       "dgen": float(parts[i+5]), "dspcl": float(parts[i+9])}
                except (ValueError, IndexError):
                    pass
    _cache[key] = out
    return out

T13 = {
 "IEMOCAP": [("all comparable utterances",1617,70.3,+0.80,+3.65),
             ("confusable intensity pair",1233,70.5,+4.62,+5.43),
             ("affect-incongruent (sarcasm-like)",85,67.1,+7.06,+4.71),
             ("emotional continuation",905,78.3,+3.76,+7.40),
             ("emotional shift",681,59.8,-2.79,-1.47),
             ("short generic turn",330,72.1,-2.12,+5.45),
             ("long turn",203,73.4,+0.99,+5.42),
             ("rare class",142,52.8,-5.63,-0.70),
             ("neutral gold",384,69.8,-11.46,-2.08)],
 "MELD":    [("all comparable utterances",2601,63.5,-6.61,-0.54),
             ("confusable intensity pair",1349,56.9,+1.78,+1.33),
             ("affect-incongruent (sarcasm-like)",54,48.1,+7.41,+3.70),
             ("emotional continuation",973,69.3,-8.94,-3.08),
             ("emotional shift",1348,58.2,-5.34,+0.67),
             ("short generic turn",715,72.7,-2.66,+3.22),
             ("long turn",38,44.7,-18.42,-5.26),
             ("rare class",116,31.0,+3.45,+1.72),
             ("neutral gold",1252,70.5,-15.65,-2.56)],
}
for ds, rows in T13.items():
    for name, n, pacc, dgen, dspcl in rows:
        for col, v, fld in (("n", n, "n"), ("ProCL acc", pacc, "procl"),
                            ("dGen", dgen, "dgen"), ("dSPCL", dspcl, "dspcl")):
            add("T13", f"{ds}/{name}", col, v,
                lambda d=ds, k=name, f=fld: cohort_table().get((d, k), {}).get(f))

# ---- Table 16: utterances gained minus lost per gold label
def modality_table():
    key = "modality"
    if key in _cache:
        return _cache[key]
    out, ds = {}, None
    for line in txt("error_analysis/outputs/modality_error_analysis.txt").splitlines():
        s = line.strip()
        if s.startswith("=== iemocap"): ds = "IEMOCAP"
        elif s.startswith("=== meld"):  ds = "MELD"
        if "voice" in s and "face" in s and "n=" in s and "voice+face" in s:
            p = s.split()
            try:
                out[(ds, p[0])] = {
                    "n":   int(s.split("n=")[1].split()[0]),
                    "+A":  int(p[p.index("voice") + 1]),
                    "+V":  int(p[p.index("face") + 1]),
                    "+AV": int(p[p.index("voice+face") + 1])}
            except (ValueError, IndexError):
                pass
        if s.startswith(("voice ", "face ", "voice+face ")) and "wins" in s:
            ch = {"voice": "+A", "face": "+V", "voice+face": "+AV"}[s.split()[0]]
            out[(ds, "net " + ch)] = {
                "wins": int(s.split("wins")[1].split()[0]),
                "losses": int(s.split("losses")[1].split()[0]),
                "net": int(s.split("net")[1].split()[0].replace("+", ""))}
    _cache[key] = out
    return out

T16 = {
 "IEMOCAP": [("frustrated",381,+29,+53,+20), ("excited",299,+16,-2,+13),
             ("angry",170,+3,-6,+6), ("happy",144,+5,+19,+4),
             ("sad",245,-10,-18,0), ("neutral",384,-10,-15,-4)],
 "MELD":    [("neutral",1256,-45,-16,+23), ("joy",402,+23,-17,+10),
             ("sadness",208,+6,+2,+6), ("disgust",68,+12,+4,0),
             ("fear",50,+2,0,-6), ("surprise",281,-8,+11,-10),
             ("anger",345,-20,-4,-23)],
}
for ds, rows in T16.items():
    for cls, n, a, v, av in rows:
        for col, val in (("n", n), ("+A", a), ("+V", v), ("+A/V", av)):
            add("T16", f"{ds}/{cls}", col, val,
                lambda d=ds, c=cls, k=col.replace("/", ""): modality_table().get((d, c), {}).get(k))

# ---- Section 5.7: channel win/loss counts and net sign test
for ds, rows in [("IEMOCAP", [("+A",116,83,+33), ("+V",114,83,+31), ("+AV",120,81,+39)]),
                 ("MELD",    [("+A",159,189,-30), ("+V",165,185,-20), ("+AV",210,210,0)])]:
    for ch, wins, losses, net in rows:
        for col, val, fld in (("wins", wins, "wins"), ("losses", losses, "losses"), ("net", net, "net")):
            add("S5.7", f"{ds}/{ch}", col, val,
                lambda d=ds, c=ch, f=fld: modality_table().get((d, "net " + c), {}).get(f))

# ---- Section 5.3: articulation-AU removal
add("S5.3", "ProCL, AU10/25/26 removed", "W-F1", 68.94,
    lambda: procl("c3__procl__iemocap__nomouthau__seed42")["wf1"])
add("S5.3", "generative, AU10/25/26 removed", "W-F1", 70.20,
    lambda: gen("c3__gen__iemocap__nomouthau__seed42")["wf1"])

# ---- Section 5.7: fusion repair / harm
def disturbance(ds, which):
    """Fusion repair / harm counts from the per-dataset block of the report."""
    key = "fused right (repair)" if which == "repair" else "fused wrong (harm)"
    inside = False
    for line in txt("error_analysis/outputs/modality_disturbance.txt").splitlines():
        head = line.strip().split()
        if head and head[0] in ("IEMOCAP", "MELD") and "disturb" in line:
            inside = (head[0] == ds)
            continue
        if inside and key in line:
            return float(line.split(":")[1].split("\u00b1")[0].strip())
    return None

def sign_test_p(ds, channel):
    """Sign-test p for one channel, from the same report."""
    inside = False
    for line in txt("error_analysis/outputs/modality_disturbance.txt").splitlines():
        head = line.strip().split()
        if head and head[0] in ("IEMOCAP", "MELD") and "disturb" in line:
            inside = (head[0] == ds)
            continue
        if inside and line.strip().startswith(f"--- {channel} ---"):
            return float(line.split("p=")[1].split(")")[0])
    return None

for ds, rep, harm in [("IEMOCAP", 29, 29), ("MELD", 101, 96)]:
    add("S5.7", f"{ds}/fusion", "repair", rep, lambda d=ds: disturbance(d, "repair"))
    add("S5.7", f"{ds}/fusion", "harm",   harm, lambda d=ds: disturbance(d, "harm"))

# ---- Section 5.7: sign test on wins against failures
for ds, rows in [("IEMOCAP", [("audio", 0.023), ("face", 0.032), ("audio+face", 0.007)]),
                 ("MELD",    [("audio", 0.12),  ("face", 0.31),  ("audio+face", 1.0)])]:
    for ch, pv in rows:
        add("S5.7", f"{ds}/{ch}", "sign-test p", pv,
            lambda d=ds, c=ch: sign_test_p(d, c))

# ---- Section 5.7: dominant corruptions (context right -> context+channel wrong)
def corruption(ds, tag, gold, new):
    base = procl(f"procl__{ds}__adapted_proto__ctx__seed42")
    other = procl(f"procl__{ds}__adapted_proto__{tag}__seed42")
    L = base["labels"]
    c = Counter()
    for g, b, n in zip(base["refs"], base["preds"], other["preds"]):
        if b == g and n != g:
            c[(L[g], L[n])] += 1
    return c[(gold, new)]

for ds, tag, ch, pairs in [
    ("iemocap", "ctx_aud", "+A", [("excited", "happy", 13), ("frustrated", "angry", 10)]),
    ("iemocap", "ctx_vis", "+V", [("neutral", "frustrated", 19), ("sad", "frustrated", 14)]),
    ("meld",    "ctx_aud", "+A", [("neutral", "joy", 41), ("neutral", "surprise", 24)]),
    ("meld",    "ctx_vis", "+V", [("neutral", "surprise", 33), ("neutral", "joy", 19)]),
]:
    for gold, new, cnt in pairs:
        add("S5.7", f"{ds.upper()}/{ch}", f"{gold}->{new}", cnt,
            lambda d=ds, t=tag, g=gold, n=new: corruption(d, t, g, n))

# ---- Section 5.1 / conclusion: the derived margins the prose states
# Published baselines exactly as Tables 3 and 4 print them (quoted, not recomputed).
SPCL_I, SPCL_M = 69.74, 67.25
CBERL_IA, CBERL_MA, CBERL_MW = 69.36, 67.78, 66.89
PRC_IA, PRC_IW, PRC_MW = 71.03, 71.95, 70.44

def _iem(tag):  return procl(f"procl__iemocap__{tag}__seed42")
def _meld(tag): return procl(f"procl__meld__{tag}__seed42")

# As printed, every one of these is built on the context + audio row (70.98 / 70.85),
# which is the earlier submission's value; the artifact gives 69.99 / 69.94.
for label, printed, fn in [
    ("W-F1 margin over SPCL-CL-ERC",      +1.11,
     lambda: _iem("adapted_proto__ctx_aud")["wf1"] - SPCL_I),
    ("Acc margin over CBERL",             +1.62,
     lambda: _iem("adapted_proto__ctx_aud")["acc"] - CBERL_IA),
    ("accuracy shortfall vs PRC-Emo",      0.05,
     lambda: PRC_IA - _iem("adapted_proto__ctx_aud")["acc"]),
    ("W-F1 shortfall vs PRC-Emo",          1.10,
     lambda: PRC_IW - _iem("adapted_proto__ctx_aud")["wf1"]),
    ("MELD shortfall vs PRC-Emo",          4.57,
     lambda: PRC_MW - _meld("adapted_proto__ctx_aud")["wf1"]),
    ("MELD shortfall vs SPCL-CL-ERC",      1.38,
     lambda: SPCL_M - _meld("adapted_proto__ctx_aud")["wf1"]),
]:
    add("S5.1", label, "as printed (ctx+A)", printed, fn)

# The same margins rebuilt on context + audio + visual, which is what the
# earlier round concluded should be the headline. These are the target values.
for label, expect, fn in [
    ("W-F1 margin over SPCL-CL-ERC",      +0.40,
     lambda: _iem("adapted_proto__ctx_aud_vis")["wf1"] - SPCL_I),
    ("Acc margin over CBERL",             +1.00,
     lambda: _iem("adapted_proto__ctx_aud_vis")["acc"] - CBERL_IA),
    ("accuracy shortfall vs PRC-Emo",      0.67,
     lambda: PRC_IA - _iem("adapted_proto__ctx_aud_vis")["acc"]),
    ("W-F1 shortfall vs PRC-Emo",          1.81,
     lambda: PRC_IW - _iem("adapted_proto__ctx_aud_vis")["wf1"]),
    ("MELD shortfall vs PRC-Emo",          5.86,
     lambda: PRC_MW - _meld("adapted_proto__ctx_aud_vis")["wf1"]),
    ("MELD shortfall vs SPCL-CL-ERC",      2.67,
     lambda: SPCL_M - _meld("adapted_proto__ctx_aud_vis")["wf1"]),
]:
    add("S5.1-fix", label, "corrected (ctx+A/V)", expect, fn)

# The MELD frozen-variant comparison inverts under the corrected row.
add("S5.1-fix", "best frozen MELD W-F1", "max over frozen rows", 64.71,
    lambda: max(_meld("frozen_head__" + t)["wf1"]
                for t in ("target","ctx","ctx_vis","ctx_aud","ctx_aud_vis")))
add("S5.1-fix", "adapted ctx+A/V MELD W-F1", "below that maximum", 64.58,
    lambda: _meld("adapted_proto__ctx_aud_vis")["wf1"])

# ---- Figure 2: cosine silhouettes in the full 4096-d space
def silhouette(ds, cfg):
    d = json.load(open(os.path.join(REPO, "results", "summary", "geometry.json")))
    for k, v in d["entries"].items():
        if v["dataset"] == ds and v["config"] == cfg:
            t = v["splits"].get("test")
            return t["silhouette"] if t else None
    return None

for ds, frozen, adapted in [("iemocap", 0.0230, 0.0492), ("meld", -0.0096, 0.0468)]:
    add("F2", ds, "frozen silhouette",  frozen,
        lambda d=ds: silhouette(d, "frozen"))
    add("F2", ds, "adapted silhouette", adapted,
        lambda d=ds: silhouette(d, "adapted"))

# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="also write the full report here")
    args = ap.parse_args()

    results, per_table = [], OrderedDict()
    for table, row, col, printed, fn in PAPER:
        try:
            got = fn()
            err = None
        except Exception as e:                                   # noqa: BLE001
            got, err = None, f"{type(e).__name__}: {e}"
        if got is None:
            verdict = "MISSING"
            delta = None
        else:
            delta = float(got) - float(printed)
            if table == "F2":
                # silhouettes live on a ~0.01-0.06 scale, so judge them relatively
                rel = abs(delta) / max(abs(float(printed)), 1e-9)
                verdict = ("match" if rel < 0.02 else
                           "match (rounding)" if rel < 0.05 else "MISMATCH")
            else:
                verdict = ("match" if abs(delta) < EXACT else
                           "match (rounding)" if abs(delta) < ROUND else "MISMATCH")
        results.append({"table": table, "row": row, "column": col,
                        "paper": printed, "repo": got, "delta": delta,
                        "verdict": verdict, "error": err})
        per_table.setdefault(table, Counter())[verdict] += 1

    order = ["T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T13","T16",
             "S5.1","S5.1-fix","S5.3","S5.7","F2"]
    name = {"T2":"Table 2  dataset statistics","T3":"Table 3  generative ERC results",
            "T4":"Table 4  ProCL vs discriminative","T5":"Table 5  published systems",
            "T6":"Table 6  input-swap control","T7":"Table 7  two-axis ablation",
            "T8":"Table 8  McNemar deltas","T9":"Table 9  component ablation",
            "T10":"Table 10 per-class metrics","T11":"Table 11 weighted/macro F1",
            "T13":"Table 13 cohort analysis","T16":"Table 16 channel gains",
            "S5.1":"Sec 5.1  margins, as printed","S5.1-fix":"Sec 5.1  margins on ctx+A/V",
            "S5.3":"Sec 5.3  articulation AUs","S5.7":"Sec 5.7  error analysis",
            "F2":"Fig. 2   representation geometry"}

    print("=" * 78)
    print("Appendix (Paper/PAKDD_All_Results.pdf) checked against this repository")
    print("=" * 78)
    print(f"{'table':<34}{'checks':>7}{'match':>7}{'round':>7}{'MISMATCH':>10}{'MISSING':>9}")
    print("-" * 78)
    tot = Counter()
    for t in order:
        c = per_table.get(t)
        if not c:
            continue
        n = sum(c.values())
        tot.update(c)
        print(f"{name[t]:<34}{n:>7}{c['match']:>7}{c['match (rounding)']:>7}"
              f"{c['MISMATCH']:>10}{c['MISSING']:>9}")
    print("-" * 78)
    print(f"{'TOTAL':<34}{sum(tot.values()):>7}{tot['match']:>7}"
          f"{tot['match (rounding)']:>7}{tot['MISMATCH']:>10}{tot['MISSING']:>9}")

    bad = [r for r in results if r["verdict"] in ("MISMATCH", "MISSING")]
    if bad:
        print("\n" + "=" * 78)
        print("Values that do not reproduce")
        print("=" * 78)
        print(f"{'table':<6}{'row':<40}{'column':<18}{'paper':>8}{'repo':>9}{'delta':>8}")
        print("-" * 78)
        for r in bad:
            g = "-" if r["repo"] is None else f"{float(r['repo']):.2f}"
            d = "-" if r["delta"] is None else f"{r['delta']:+.2f}"
            print(f"{r['table']:<6}{r['row'][:39]:<40}{r['column'][:17]:<18}"
                  f"{float(r['paper']):>8.2f}{g:>9}{d:>8}")
            if r["error"]:
                print(f"        ! {r['error']}")

    if args.json:
        json.dump({"summary": {t: dict(c) for t, c in per_table.items()},
                   "checks": results}, open(args.json, "w"), indent=1)
        print(f"\nwrote {args.json}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
