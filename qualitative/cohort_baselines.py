#!/usr/bin/env python3
"""Three-way qualitative cohort analysis: ProCL vs generative vs SPCL-CL-ERC.

Extends qualitative/qualitative_patterns.py (same cohort rules, imported from it) with
the reproduced SPCL-CL-ERC baseline as a third system, and adds two statistics the
original lacked:

  * a paired t-test over the seeds on the per-cohort accuracy delta (undefined,
    and reported as null, when a single seed is analysed);
  * the *excess* advantage -- the per-cohort delta minus the same system pair's
    delta over all utterances. This is the statistic that matters here, because our
    SPCL reproduction uses one fixed hyperparameter configuration while the authors
    grid-searched per seed, so it scores below the published figure. A raw cohort
    delta partly just re-reports that overall gap; the excess does not.

SPCL ALIGNMENT. The SPCL dumps store predictions in SPCL's own data order with no
utterance ids. data_process.build_dataset() walks dialogues in file order and
utterances in order, emitting one row per utterance whose label >= 0, so that walk
reproduces the dump order exactly. Two gates guard the reconstruction:

  1. the reconstructed label sequence must match each dump's own `references`
     element-wise (every seed analysed, both datasets);
  2. every mapped (SPCL row -> our row) pair must agree on gold.

Either gate failing exits non-zero rather than reporting numbers.

The reproduction is for paired/qualitative use only. Cite the published SPCL figures
in any results table -- never these.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # see memory: unpinned BLAS is ~160x slower

import csv
import importlib.util
import json
import math
import re
import statistics as st
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPCL = ROOT / "baselines/spcl"
EMOB = ROOT / "baselines/emoberta"
# This repository ships the seed-42 runs, which are the ones the paper reports.
# PROCL_SEEDS takes any comma-separated set, e.g. PROCL_SEEDS=42,43,44,45,46 once
# the other seeds are present; anything other than the default is written to a
# tagged filename, so it cannot overwrite the artefacts the paper cites.
DEFAULT_SEEDS = [42]
SEEDS = [int(x) for x in os.environ.get("PROCL_SEEDS", ",".join(map(str, DEFAULT_SEEDS))).split(",")]

# EmoBERTa's IEMOCAP label names differ from ours; MELD's coincide.
EMOB_LABELS = {"iemocap": {"neutral": "neutral", "frustration": "frustrated",
                           "sadness": "sad", "anger": "angry",
                           "excited": "excited", "happiness": "happy"},
               "meld": {k: k for k in ("neutral", "joy", "surprise", "anger",
                                       "sadness", "disgust", "fear")}}
COND = "ctx_aud_vis"                        # headline ProCL configuration
# Output files carry the seed set unless it is the full five, so a single-seed
# run cannot overwrite the artefacts the paper cites.
TAG = "" if SEEDS == DEFAULT_SEEDS else "_seed" + "_".join(str(x) for x in SEEDS)


_s = importlib.util.spec_from_file_location("qp", ROOT / "qualitative/qualitative_patterns.py")
qp = importlib.util.module_from_spec(_s)
_s.loader.exec_module(qp)
_w = importlib.util.spec_from_file_location(
    "withheld_inputs", ROOT / "scripts/withheld_inputs.py")
withheld = importlib.util.module_from_spec(_w); _w.loader.exec_module(withheld)


# ----------------------------------------------------------------- statistics
def ttest_rel(xs):
    """Two-sided one-sample t-test on paired per-seed deltas, df=len(xs)-1."""
    n = len(xs)
    m = st.mean(xs)
    if n < 2:
        return m, None
    sd = st.stdev(xs)
    if sd == 0:
        return m, (0.0 if m != 0 else 1.0)
    t = abs(m / (sd / n ** 0.5))
    df = n - 1
    norm = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    pdf = lambda x: norm * (1 + x * x / df) ** (-(df + 1) / 2)
    hi, N = t + 60.0, 200000                # Simpson's rule on the upper tail
    h = (hi - t) / N
    acc = sum((1 if i in (0, N) else (4 if i % 2 else 2)) * pdf(t + i * h)
              for i in range(N + 1))
    return m, min(1.0, 2 * acc * h / 3)


def mcnemar(b, c):
    """Exact two-sided McNemar on discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


# -------------------------------------------------------- SPCL row order + map
def spcl_rows(ds):
    """SPCL's test rows in dump order, reconstructed from its raw inputs."""
    if ds == "iemocap":
        data = json.loads(withheld.require(
            SPCL / "upstream/IEMOCAP/test_data.json",
            "qualitative/outputs/cohort_baselines.{json,txt}", ROOT).read_text(encoding="utf8"))
        out = []
        for di, dialog in enumerate(data):
            for ui, u in enumerate(dialog):
                if u.get("label") is None:
                    continue                # build_dataset skips label < 0
                out.append({"dlg": di, "utt": ui,
                            "speaker": u["speaker"].upper(),
                            "text": u["text"].replace("[LAUGHTER]", ""),
                            "label": u["label"]})
        return out
    out = []
    with open(SPCL / "upstream/MELD/test_sent_emo.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            out.append({"dlg": int(r["Dialogue_ID"]), "utt": int(r["Utterance_ID"]),
                        "speaker": r["Speaker"],
                        "text": r["Utterance"].replace("’", "'").replace('"', ""),
                        "label": r["Emotion"].lower()})
    return out


def _norm(t):
    t = t.replace("[LAUGHTER]", "").replace("’", "'").replace('"', "")
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _map_by_text(rows, recs, gold, who, ds):
    """row index in `rows` -> our row index, matched on normalised utterance text.

    Duplicate texts are consumed in order, preferring a candidate whose gold
    agrees, so repeated one-word turns ("Yeah", "What?") cannot cross-match to a
    row carrying a different label.
    """
    ours = {}
    for i, r in enumerate(recs):
        ours.setdefault(_norm(r["text"]), []).append(i)
    used, m = set(), {}
    for j, row in enumerate(rows):
        cand = [i for i in ours.get(_norm(row["text"]), []) if i not in used]
        if not cand:
            sys.exit(f"{ds}/{who}: row {j} has no counterpart in our test set: "
                     f"{row['text'][:60]!r}")
        if len(cand) > 1:
            lab = [i for i in cand if gold[i].startswith(row["label"][:3])]
            cand = lab or cand
        m[j] = cand[0]
        used.add(cand[0])
    bad = [j for j, i in m.items() if not gold[i].startswith(rows[j]["label"][:3])]
    if bad:
        sys.exit(f"{ds}/{who}: {len(bad)} mapped pairs disagree on gold "
                 f"(first {bad[:5]})")
    return m, used


def dumps_present(ds, which):
    """(n_found, n_expected) for a comparator's dumps at the current seed set."""
    base = {"spcl": SPCL / "results/spcl__%s__seed%d.json",
            "emoberta": EMOB / "results/emoberta__%s__seed%d.json"}[which]
    found = sum(1 for s in SEEDS if Path(str(base) % (ds, s)).exists())
    return found, len(SEEDS)


def emoberta_aligned(ds, recs, gold, log):
    """EmoBERTa predictions on our row indices, aligned by utterance id.

    The dumps carry the utterance id of every row (we patched the dataset to
    record it, because upstream shuffles dialogue order per seed, so row order is
    not stable across seeds). Each id names a file under the authors' raw-texts,
    which gives the text we match onto our split. Three gates: every seed must
    cover the same id set, each dump's own reference must equal the label in that
    id's file, and every mapped pair must agree on gold.
    """
    DS = {"iemocap": "IEMOCAP", "meld": "MELD"}[ds]
    lab = EMOB_LABELS[ds]
    dumps = {}
    for s in SEEDS:
        f = EMOB / f"results/emoberta__{ds}__seed{s}.json"
        if not f.exists():
            sys.exit(f"{ds}: missing EmoBERTa dump {f}")
        dumps[s] = json.loads(f.read_text())

    id_sets = {s: set(d["uttids"]) for s, d in dumps.items()}
    base = id_sets[SEEDS[0]]
    for s, ids in id_sets.items():
        if ids != base:
            sys.exit(f"{ds} seed{s}: EmoBERTa id set differs from seed{SEEDS[0]} "
                     f"({len(ids ^ base)} symmetric difference)")
    log(f"  id gate:    all {len(SEEDS)} seeds cover the same {len(base)} utterance ids")

    # read each id's own source file: text for matching, label for verification
    src = {}
    for uid in base:
        f = withheld.require(
            EMOB / f"upstream/multimodal-datasets/{DS}/raw-texts/test/{uid}.json",
            "qualitative/outputs/cohort_baselines.{json,txt}", ROOT)
        j = json.loads(f.read_text())
        src[uid] = {"text": j["Utterance"].strip(), "label": lab[j["Emotion"]],
                    "speaker": j["Speaker"]}
    for s, d in dumps.items():
        bad = [u for u, r in zip(d["uttids"], d["references"])
               if src[u]["label"] != lab[r]]
        if bad:
            sys.exit(f"{ds} seed{s}: {len(bad)} dump references disagree with the "
                     f"source files (first {bad[:3]})")
    log(f"  ref gate:   dump references == source-file labels for all seeds")

    order = sorted(base)
    rows = [{"text": src[u]["text"], "label": src[u]["label"]} for u in order]
    m, used = _map_by_text(rows, recs, gold, "emoberta", ds)
    id2our = {order[j]: i for j, i in m.items()}
    log(f"  map gate:   {len(m)}/{len(rows)} EmoBERTa rows mapped, all golds agree; "
        f"{len(recs) - len(used)} of our {len(recs)} rows have no counterpart")

    per_seed = []
    for s in SEEDS:
        d = dumps[s]
        row = [None] * len(recs)
        for uid, pred in zip(d["uttids"], d["predictions"]):
            row[id2our[uid]] = lab[pred]
        per_seed.append(row)
    return per_seed


def spcl_aligned(ds, recs, gold, log):
    """[(our_row_index -> prediction)] per seed, as full-length lists with None gaps."""
    rows = spcl_rows(ds)
    dumps = {}
    for s in SEEDS:
        p = SPCL / f"results/spcl__{ds}__seed{s}.json"
        if not p.exists():
            sys.exit(f"{ds}: missing SPCL dump {p}")
        dumps[s] = json.loads(p.read_text())

    # gate 1: reconstructed order must reproduce every dump's reference sequence
    for s, d in dumps.items():
        ref = d["references"]
        if len(ref) != len(rows):
            sys.exit(f"{ds} seed{s}: dump has {len(ref)} rows, reconstruction {len(rows)}")
        bad = [i for i in range(len(ref)) if not rows[i]["label"].startswith(ref[i])]
        if bad:
            sys.exit(f"{ds} seed{s}: reconstruction disagrees with dump references "
                     f"at {len(bad)} rows (first {bad[:5]})")
    log(f"  order gate: reconstruction == dump references for all {len(SEEDS)} seeds "
        f"({len(rows)} rows)")

    # map SPCL rows onto our rows (gate 2: every mapped pair agrees on gold)
    m, used = _map_by_text(rows, recs, gold, "spcl", ds)
    log(f"  map gate:   {len(m)}/{len(rows)} SPCL rows mapped, all golds agree; "
        f"{len(recs) - len(used)} of our {len(recs)} rows have no SPCL counterpart")

    # SPCL label names are truncated on IEMOCAP (hap/exc/fru/ang/sad/neu)
    short2full = {}
    for j, i in m.items():
        short2full.setdefault(dumps[SEEDS[0]]["references"][j], gold[i])
    unknown = set(short2full.values()) - set(gold)
    if unknown:
        sys.exit(f"{ds}: label map produced unknown names {unknown}")
    log(f"  label map:  {short2full}")

    per_seed = []
    for s in SEEDS:
        row = [None] * len(recs)
        for j, i in m.items():
            row[i] = short2full.get(dumps[s]["predictions"][j], dumps[s]["predictions"][j])
        per_seed.append(row)
    return per_seed, {100 * dumps[s]["metrics"]["weighted_f1"]: None for s in SEEDS}


# ---------------------------------------------------------------------- report
ALL_COMPARATORS = ["gen", "spcl", "emoberta"]
PRETTY = {"gen": "generative", "spcl": "SPCL-CL-ERC", "emoberta": "EmoBERTa"}


def comparator_status():
    """Which comparators have a complete dump set on EVERY dataset.

    A baseline still running would otherwise either abort the whole report or,
    worse, be reported on one dataset and silently absent on the other. Instead
    it is dropped from the comparator set, and the reason is recorded so the
    document can say which systems it does and does not cover.
    """
    ok, dropped = [], {}
    for c in ALL_COMPARATORS:
        if c == "gen":
            ok.append(c)
            continue
        counts = {ds: dumps_present(ds, c) for ds in ("iemocap", "meld")}
        if all(f == w for f, w in counts.values()):
            ok.append(c)
        else:
            dropped[c] = {ds: f"{f}/{w}" for ds, (f, w) in counts.items()}
    return ok, dropped


# Resolved once at import so every consumer agrees on the comparator set.
COMPARATORS, DROPPED = comparator_status()


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    if DROPPED:
        log("NOT COVERED: " + "; ".join(
            f"{PRETTY[c]} (dumps " + ", ".join(f"{k} {v}" for k, v in st_.items()) + ")"
            for c, st_ in DROPPED.items()))
        log("These baselines are still running, so they are left out of the comparator set "
            "entirely rather than being reported on one dataset and not the other. Rerun once "
            "they finish.")
        log("")

    report = {}
    for ds in ("iemocap", "meld"):
        labels = qp.labels_of(ds)
        recs = qp.qual.load_dataset(ds)
        gold = [r["gold"] for r in recs]
        pg = qp.prev_gold(ds, recs, labels)
        coh = qp.cohorts(ds, recs, pg)

        log(f"\n{'=' * 130}")
        log(f"{ds.upper()}   ProCL {COND}  vs  " +
            "  vs  ".join(PRETTY[c] for c in COMPARATORS) +
            f"   {len(SEEDS)} seeds each")
        log(f"{'=' * 130}")

        procl = []
        for s in SEEDS:
            pr, ref = qp.procl_pred(ds, COND, s, labels)
            if pr is None:
                sys.exit(f"{ds}: missing ProCL {COND} seed{s}")
            if ref != gold:
                sys.exit(f"{ds} {COND} seed{s}: reference mismatch")
            procl.append(pr)

        sysd = {}
        gen = [g for g in (qp.gen_pred(ds, s, recs) for s in SEEDS) if g]
        if len(gen) != len(SEEDS):
            log(f"  NOTE: only {len(gen)}/{len(SEEDS)} generative seeds aligned")
        sysd["gen"] = gen
        loader = {"spcl": lambda: spcl_aligned(ds, recs, gold, log)[0],
                  "emoberta": lambda: emoberta_aligned(ds, recs, gold, log)}
        for c in COMPARATORS:
            if c == "gen":
                continue
            log(f"  {PRETTY[c]}:")
            sysd[c] = loader[c]()

        # analysis restricted to rows every system covers
        ok = [i for i in range(len(gold))
              if all(sysd[c][0][i] is not None for c in COMPARATORS)]

        def accs(preds, ix):
            return [100 * sum(p[i] == gold[i] for i in ix) / len(ix) for p in preds]

        o_p = accs(procl, ok)
        o_c = {c: accs(sysd[c], ok) for c in COMPARATORS}
        o_d = {c: [a - b for a, b in zip(o_p, o_c[c])] for c in COMPARATORS}
        log(f"\n  all utterances (n={len(ok)}):  ProCL {st.mean(o_p):.1f}   " +
            "   ".join(f"{PRETTY[c]} {st.mean(o_c[c]):.1f}" for c in COMPARATORS))
        log("  overall gap:  " +
            "   ".join(f"d({PRETTY[c]}) {st.mean(o_d[c]):+.2f}" for c in COMPARATORS))
        log("\n  Per cohort. 'd' is the accuracy gap in that cohort; 'excess' is that gap minus")
        log("  the same pair's gap over all utterances. p: paired t-test over seeds, df=4.")
        log("  'McN' counts the seeds where exact McNemar on that cohort reaches p<0.05.")
        log("")
        hdr = f"{'cohort':34}{'n':>5}{'ProCL':>7}"
        for c in COMPARATORS:
            hdr += f"{PRETTY[c][:8]:>9}"
        for c in COMPARATORS:
            hdr += f"{'d ' + c[:4]:>8}{'excess':>8}{'p':>9}{'McN':>5}"
        log(hdr)
        log("-" * len(hdr))

        rows = {}
        for name, ix in coh.items():
            ixv = [i for i in ix if i in set(ok)]
            if not ixv:
                continue
            c_p = accs(procl, ixv)
            cell = {"n": len(ixv), "procl": st.mean(c_p)}
            line = f"{name:34}{len(ixv):5d}{st.mean(c_p):7.1f}"
            tail = ""
            small = len(ixv) < 30
            for c in COMPARATORS:
                c_c = accs(sysd[c], ixv)
                d, p_d = ttest_rel([a - b for a, b in zip(c_p, c_c)])
                if small:
                    e = p_e = None
                else:
                    e, p_e = ttest_rel([(a - b) - dd
                                        for a, b, dd in zip(c_p, c_c, o_d[c])])
                mps = []
                for pr, q in zip(procl, sysd[c]):
                    b = sum(1 for i in ixv if pr[i] == gold[i] and q[i] != gold[i])
                    w = sum(1 for i in ixv if pr[i] != gold[i] and q[i] == gold[i])
                    mps.append(mcnemar(b, w))
                nsig = sum(1 for x in mps if x < 0.05)
                line += f"{st.mean(c_c):9.1f}"
                f = (f"{e:+8.2f}" if e is not None else f"{'-':>8}")
                g = (f"{p_e:8.4f}" + ("*" if p_e < 0.05 else " ")
                     if p_e is not None else f"{'-':>9}")
                tail += f"{d:+8.2f}{f}{g}{nsig:4d}/5"[:30]
                cell[c] = {"acc": st.mean(c_c), "delta": d, "p_delta": p_d,
                           "excess": e, "p_excess": p_e,
                           "mcnemar": mps, "n_seeds_mcnemar_sig": nsig}
            log(line + tail)
            cell["excess_suppressed_small_n"] = small
            rows[name] = cell
        log("  * p < 0.05.  excess omitted where n < 30.")

        # unanimous disagreements, by cohort, against each comparator
        uni = {}
        for c in COMPARATORS:
            ex = {"procl_only": [], "other_only": []}
            for i in ok:
                pr = [p[i] == gold[i] for p in procl]
                ot = [o[i] == gold[i] for o in sysd[c]]
                if all(pr) and not any(ot):
                    ex["procl_only"].append(i)
                if all(ot) and not any(pr):
                    ex["other_only"].append(i)
            log(f"\n  Unanimous disagreements vs {PRETTY[c]} (right on all {len(SEEDS)} "
                f"seeds / wrong on all {len(SEEDS)}):  ProCL-only {len(ex['procl_only'])}, "
                f"{c}-only {len(ex['other_only'])}")
            for side in ("procl_only", "other_only"):
                cnt = Counter()
                for i in ex[side]:
                    for nm, ixx in coh.items():
                        if i in ixx:
                            cnt[nm] += 1
                n = len(ex[side])
                log(f"    {side} (n={n}):")
                for k, v in cnt.most_common():
                    log(f"       {k:40s}{v:4d}  {100 * v / max(n, 1):5.1f}%")
            uni[c] = {k: len(v) for k, v in ex.items()}
            uni[c + "_idx"] = ex

        report[ds] = {"cond": COND, "seeds": SEEDS, "n_analysed": len(ok),
                      "comparators": COMPARATORS, "pretty": PRETTY,
                      "comparators_not_covered": DROPPED,
                      "overall": {"procl": st.mean(o_p),
                                  **{c: st.mean(o_c[c]) for c in COMPARATORS},
                                  **{f"delta_{c}": st.mean(o_d[c]) for c in COMPARATORS}},
                      "cohorts": rows, "unanimous": uni, "rules": qp.RULES}

    out = ROOT / "qualitative/outputs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"cohort_baselines{TAG}.txt").write_text("\n".join(lines) + "\n")
    (out / f"cohort_baselines{TAG}.json").write_text(json.dumps(report, indent=1))
    print(f"\nwrote {(out / ('cohort_baselines' + TAG + '.txt')).relative_to(ROOT)}"
          f"\n      {out / ('cohort_baselines' + TAG + '.json')}")


if __name__ == "__main__":
    main()
