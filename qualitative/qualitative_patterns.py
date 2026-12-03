#!/usr/bin/env python3
"""Qualitative pattern analysis: which dialogue phenomena each pipeline handles.

Not a benchmark. The point is to characterise *behaviour*: cohorts are defined by
a dialogue phenomenon (affect-incongruent / sarcasm-like wording, emotional
shift, short generic turns, confusable intensity pairs, rare classes), and for
each cohort we ask which system is right and look at the actual utterances.

Cohort rules are lexical/structural proxies, stated in RULES below, because
neither IEMOCAP nor MELD ships sarcasm or shift annotation. They are
deliberately simple so a reader can check them against the printed examples.

ProCL predictions come from results/procl/. Generative predictions are recovered
per seed from whichever tree holds that seed's checkpoints (seeds 42-44 were run
in an optional second tree), aligned onto source order by align_predictions and verified
against each row's own gold before use.
"""
import os
import importlib.util
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Optional second tree to search for generative dumps. Everything this repository
# analyses is under ROOT, so this collapses onto ROOT unless PROCL_ALT_ROOT is set.
ALT_ROOT = Path(os.environ.get("PROCL_ALT_ROOT", ROOT))
OUTPUTS = ROOT / "qualitative/outputs"

_s = importlib.util.spec_from_file_location("qual", ROOT / "scripts/qualitative_examples.py")  # shared helper
qual = importlib.util.module_from_spec(_s); _s.loader.exec_module(qual)
_a = importlib.util.spec_from_file_location("align", ROOT / "scripts/align_predictions.py")
align = importlib.util.module_from_spec(_a); _a.loader.exec_module(align)

# This repository ships the seed-42 runs, which are the ones the paper reports.
# PROCL_SEEDS takes any comma-separated set, e.g. PROCL_SEEDS=42,43,44,45,46 once
# the other seeds are present; anything other than the default is written to a
# tagged filename, so it cannot overwrite the artefacts the paper cites.
DEFAULT_SEEDS = [42]
SEEDS = [int(x) for x in os.environ.get("PROCL_SEEDS", ",".join(map(str, DEFAULT_SEEDS))).split(",")]
VARIANT = "adapted_proto"
# Output files carry the seed set unless it is the full five, so a single-seed
# run cannot overwrite the artefacts the paper cites.
TAG = "" if SEEDS == DEFAULT_SEEDS else "_seed" + "_".join(str(x) for x in SEEDS)
PROCL_CONDS = ["ctx", "ctx_aud", "ctx_vis", "ctx_aud_vis"]

POS = {"happy", "excited", "joy"}
NEG = {"sad", "sadness", "angry", "anger", "frustrated", "disgust", "fear"}

# Surface-polarity lexicons for the incongruence (sarcasm-like) proxy.
POS_LEX = re.compile(r"\b(great|wonderful|perfect|love|lovely|nice|thanks|thank you|"
                     r"terrific|fantastic|awesome|brilliant|sure|fine|good|happy|glad|"
                     r"congratulations|beautiful|amazing|excellent|sweet|delighted)\b", re.I)
NEG_LEX = re.compile(r"\b(hate|awful|terrible|horrible|stupid|idiot|damn|hell|sick|"
                     r"disgusting|never|worst|ugly|shut up|angry|mad|sorry|afraid|"
                     r"scared|upset|hurt|cry|crying|annoying|ridiculous)\b", re.I)
INTENS = {"iemocap": [{"happy", "excited"}, {"angry", "frustrated"}, {"sad", "frustrated"}],
          "meld":    [{"anger", "disgust"}, {"surprise", "joy"}, {"sadness", "fear"}]}
RARE = {"iemocap": {"happy"}, "meld": {"fear", "disgust"}}

RULES = {
 "affect-incongruent (sarcasm-like)":
   "surface wording carries one polarity while the gold label carries the opposite "
   "(positive lexicon with a negative gold, or negative lexicon with a positive gold)",
 "emotional shift":
   "gold label differs from the previous utterance's gold label",
 "emotional continuation":
   "gold label equals the previous utterance's gold label",
 "short generic turn":
   "three words or fewer",
 "long turn":
   "more than 25 words",
 "confusable intensity pair":
   "gold is in a pair the literature reports as routinely confused "
   "(happy/excited, angry/frustrated on IEMOCAP; anger/disgust, surprise/joy, sadness/fear on MELD)",
 "rare class":
   "gold is a minority class (happy on IEMOCAP; fear or disgust on MELD)",
 "neutral gold":
   "gold label is neutral",
}


def labels_of(ds):
    p = ROOT / f"results/procl/procl__{ds}__{VARIANT}__ctx_aud_vis__seed{SEEDS[0]}.json"
    return json.loads(p.read_text())["labels"]


def procl_pred(ds, cond, seed, labels):
    p = ROOT / f"results/procl/procl__{ds}__{VARIANT}__{cond}__seed{seed}.json"
    if not p.exists():
        return None, None
    d = json.loads(p.read_text())
    return [labels[i] for i in d["predictions"]], [labels[i] for i in d["references"]]


def gen_pred(ds, seed, recs):
    """Per-utterance generative predictions for gen__<ds>__aud_vis__seed<seed>."""
    tag = f"gen__{ds}__aud_vis__seed{seed}"
    gold = [r["gold"] for r in recs]
    for root in (ROOT, ALT_ROOT):
        align.ROOT = root                      # gen_aligned globs ROOT at call time
        which = "primary" if root == ROOT else "alt"
        try:
            keys, src_gold = align.src_keys(ds)
            out, msg = align.gen_aligned(tag, keys, src_gold)
        except Exception as e:
            print(f"    [gen {tag}] {which}: {type(e).__name__}: {e}")
            continue
        if not out:
            print(f"    [gen {tag}] {which}: {msg}")
            continue
        pred = [x[0] if x else None for x in out]
        n_ok = sum(x is not None for x in pred)
        # every aligned row's recovered reference must equal that row's own gold
        bad = sum(1 for i, x in enumerate(out) if x and x[1] != gold[i])
        if bad:
            print(f"    [gen {tag}] {which}: {bad} reference mismatches -- rejected")
            continue
        if n_ok > 0.9 * len(gold):
            print(f"    [gen {tag}] {which}: {msg}")
            return pred
        print(f"    [gen {tag}] {which}: only {n_ok}/{len(gold)} aligned")
    return None


def prev_gold(ds, recs, labels):
    src = json.loads(qual.withheld.require(
        ROOT / f"data/{ds}.test.json",
        "qualitative/outputs/qualitative_patterns.{json,txt}", ROOT).read_text())
    out, bad = [], 0
    for r in recs:
        seq = src[r["conv"]]["labels"]
        k = r["utt"]
        if labels[seq[k]] != r["gold"]:
            bad += 1
        out.append(labels[seq[k - 1]] if k > 0 else None)
    if bad:
        sys.exit(f"{ds}: dialogue codes disagree with prompt gold on {bad} rows")
    return out


def cohorts(ds, recs, pg):
    """idx -> set of cohort names."""
    out = {k: [] for k in RULES}
    for i, r in enumerate(recs):
        t, g = r["text"], r["gold"]
        pos, neg = bool(POS_LEX.search(t)), bool(NEG_LEX.search(t))
        if (pos and g in NEG) or (neg and g in POS):
            out["affect-incongruent (sarcasm-like)"].append(i)
        if pg[i] is not None:
            (out["emotional shift"] if g != pg[i] else out["emotional continuation"]).append(i)
        n = len(t.split())
        if n <= 3:
            out["short generic turn"].append(i)
        if n > 25:
            out["long turn"].append(i)
        if any(g in pr for pr in INTENS[ds]):
            out["confusable intensity pair"].append(i)
        if g in RARE[ds]:
            out["rare class"].append(i)
        if g == "neutral":
            out["neutral gold"].append(i)
    return out


def acc(pred, gold, ix):
    ix = [i for i in ix if pred[i] is not None]
    if not ix:
        return None, 0
    return 100.0 * sum(pred[i] == gold[i] for i in ix) / len(ix), len(ix)


def main():
    report = {}
    for ds in ("iemocap", "meld"):
        labels = labels_of(ds)
        recs = qual.load_dataset(ds)
        pg = prev_gold(ds, recs, labels)
        coh = cohorts(ds, recs, pg)
        gold = [r["gold"] for r in recs]

        systems = {}
        for cond in PROCL_CONDS:
            per = []
            for s in SEEDS:
                p, ref = procl_pred(ds, cond, s, labels)
                if p is None:
                    continue
                assert ref == gold, f"{ds} {cond} seed{s}: reference mismatch"
                per.append(p)
            if per:
                systems[f"ProCL {cond}"] = per
        gper = [g for g in (gen_pred(ds, s, recs) for s in SEEDS) if g]
        if gper:
            systems["Generative ctx+A/V(full prompt)"] = gper
        print(f"\n{'='*100}\n{ds.upper()}  cohort accuracy, mean over seeds "
              f"(ProCL n={len(systems.get('ProCL ctx_aud_vis',[]))}, "
              f"generative n={len(gper)})\n{'='*100}")
        hdr = f"{'cohort':36} {'n':>5} " + " ".join(f"{k.split()[-1][:11]:>11}" for k in systems)
        print(hdr); print("-"*len(hdr))
        tab = {}
        for name, ix in coh.items():
            cells = {}
            for sysname, preds in systems.items():
                vals = [acc(p, gold, ix)[0] for p in preds]
                vals = [v for v in vals if v is not None]
                cells[sysname] = st.mean(vals) if vals else None
            tab[name] = {"n": len(ix), "acc": cells}
            print(f"{name:36} {len(ix):5d} " +
                  " ".join(f"{cells[k]:11.1f}" if cells[k] is not None else f"{'-':>11}"
                           for k in systems))
        report[ds] = {"rules": RULES, "cohorts": tab,
                      "systems": {k: len(v) for k, v in systems.items()}}

        # concrete disagreements: ProCL right / generative wrong and vice versa
        if gper:
            pa = systems.get("ProCL ctx_aud_vis")
            ex = {"procl_only": [], "gen_only": []}
            for i in range(len(gold)):
                if gper[0][i] is None:
                    continue
                pr = [p[i] == gold[i] for p in pa]
                ge = [g[i] == gold[i] for g in gper]
                if all(pr) and not any(ge):
                    ex["procl_only"].append(i)
                if all(ge) and not any(pr):
                    ex["gen_only"].append(i)
            print(f"\n  unanimous disagreements: ProCL right/gen wrong = {len(ex['procl_only'])}, "
                  f"gen right/ProCL wrong = {len(ex['gen_only'])}")
            for side, tag in (("procl_only", "ProCL right, generative wrong"),
                              ("gen_only", "generative right, ProCL wrong")):
                print(f"\n  --- {tag} (first 6) ---")
                for i in ex[side][:6]:
                    r = recs[i]
                    cs = [c for c, ix in coh.items() if i in ix]
                    print(f"   [{r['speaker']}] \"{r['text'][:96]}\"")
                    print(f"      gold={r['gold']}  procl={pa[0][i]}  gen={gper[0][i]}  cohorts={cs}")
            report[ds]["examples"] = {k: v[:40] for k, v in ex.items()}

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / f"qualitative_patterns{TAG}.json").write_text(json.dumps(report, indent=1))
    print(f"\nwrote {(OUTPUTS / ('qualitative_patterns' + TAG + '.json')).relative_to(ROOT)}")


class _Tee:
    """Mirror stdout into a buffer so the .txt output is the console transcript."""

    def __init__(self):
        self.buf = []

    def write(self, s):
        sys.__stdout__.write(s)
        self.buf.append(s)

    def flush(self):
        sys.__stdout__.flush()


if __name__ == "__main__":
    import contextlib
    tee = _Tee()
    with contextlib.redirect_stdout(tee):
        main()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    dest = OUTPUTS / f"qualitative_patterns{TAG}.txt"
    dest.write_text("".join(tee.buf))
    print(f"      {dest}")
