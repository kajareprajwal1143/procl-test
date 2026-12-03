#!/usr/bin/env python3
"""Recompute the Section 5.5 error categories with an explicit rule per category.

The submitted section states no detection rule, so every rule is written out here
and applied identically to both datasets and every seed in SEEDS. Writes
error_analysis/outputs/error_categories.json.

Analysis condition is ProCL adapted+prototypes, context+audio for BOTH datasets:
that is the condition the submitted section names for IEMOCAP, and using it for
MELD too is what makes the two tables comparable.

Two categories carry two defensible rules, and the choice matters:
  withheld facial evidence / misleading audio
    evidence reading  (primary; matches the submitted wording "supports the gold
                       label") -- the descriptor is consistent with gold/pred.
    prediction-flip reading (reported alongside, stricter) -- supplying the face,
                       or removing the audio, actually corrects the error.
"""
import os
import importlib.util
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location("qual", ROOT / "scripts/qualitative_examples.py")
qual = importlib.util.module_from_spec(_s)
_s.loader.exec_module(qual)

# The seed the paper reports. PROCL_SEEDS accepts any comma-separated set.
SEEDS = [int(x) for x in os.environ.get("PROCL_SEEDS", "42").split(",")]
COND = "ctx_aud_vis"
VARIANT = "adapted_proto"

# Counterfactual conditions for the strict (prediction-flip) rules. A strict rule
# asks whether changing ONE channel corrects the prediction, so the baseline must
# differ from COND in exactly that channel.
#   no_aud : COND with the prosody block removed  -> isolates audio
#   no_vis : COND with the Action Unit block removed (only if COND has one)
#   add_vis: COND with an Action Unit block added (only if COND lacks one)
# With COND = ctx_aud_vis the face is already in the input, so the only testable
# facial counterfactual is REMOVAL: the strict facial figure then counts errors
# that removing the face corrects, i.e. the face misled the model, which is the
# opposite sense to the ctx_aud case where adding the face corrects it.
_CF = {
    "ctx_aud":     {"no_aud": "ctx",     "no_vis": None,      "add_vis": "ctx_aud_vis"},
    "ctx_aud_vis": {"no_aud": "ctx_vis", "no_vis": "ctx_aud", "add_vis": None},
}
if COND not in _CF:
    sys.exit(f"no counterfactual baselines defined for COND={COND}")
CF = _CF[COND]
FACE_CF = CF["add_vis"] or CF["no_vis"]
FACE_SENSE = ("adding the face corrects the prediction" if CF["add_vis"]
              else "removing the face corrects the prediction")

# Valence sign. neutral is 0; MELD "surprise" is 0 because it is valence-ambiguous
# and the submitted section gives it a category of its own, so it must never also
# score as a valence flip.
VAL = {"happy": +1, "excited": +1, "joy": +1,
       "sad": -1, "sadness": -1, "angry": -1, "anger": -1,
       "frustrated": -1, "disgust": -1, "fear": -1,
       "neutral": 0, "surprise": 0}
# Rough arousal rank, 0 (calm) .. 3 (activated).
AROUSAL = {"neutral": 0, "sad": 1, "sadness": 1, "frustrated": 2, "happy": 2,
           "joy": 2, "disgust": 2, "fear": 2, "angry": 3, "anger": 3,
           "excited": 3, "surprise": 3}
# AUs that speaking itself produces. Excluded from the facial-evidence rule:
# they fire on any talking face, so they are not evidence about affect.
ARTIC = {"Jaw drop", "Lips part", "Chin raiser", "Upper lip raiser", "Lip stretcher"}
# Conventional affective reading of each remaining AU -> labels it is consistent with.
AU_OK = {
    "Lip corner puller": {"happy", "excited", "joy"},
    "Cheek raiser": {"happy", "excited", "joy"},
    "Brow lowerer": {"angry", "anger", "frustrated", "disgust", "sad", "sadness"},
    "Inner brow raiser": {"sad", "sadness", "fear"},
    "Outer brow raiser": {"surprise", "fear"},
    "Upper lid raiser": {"surprise", "fear", "excited"},
    "Lid tightener": {"angry", "anger", "frustrated", "disgust"},
    "Nose wrinkler": {"disgust"},
    "Lip corner depressor": {"sad", "sadness"},
    "Dimpler": {"frustrated", "disgust"},
    "Lip tightener": {"angry", "anger", "frustrated"},
}
AU_RE = re.compile(r"([A-Z][A-Za-z ]+?) \(intensity: ([0-9.]+)\)")

RULES = {
    "human disagreement": "prediction matches a minority annotator - NOT COMPUTABLE (no per-annotator labels on disk)",
    "withheld facial evidence": (
        "a non-articulation AU in the visual block reads as consistent with gold"
        + (" (the block is not in the input at this condition)" if COND == "ctx_aud"
           else " yet the model, which did see it, still erred")),
    "misleading audio": "prosody arousal sits closer to the predicted class than to gold",
    "context copying": "pred == previous utterance's gold label, and gold shifted away from it",
    "neutral flattening": "gold != neutral and pred == neutral",
    "neutral overreading": "gold == neutral and pred != neutral",
    "happy/excited confusion": "{gold,pred} == {happy, excited}",
    "anger/frustration confusion": "{gold,pred} == {angry, frustrated}",
    "valence flip": "gold and pred have opposite valence sign (surprise counted as neutral)",
    "same-valence confusion": "gold != pred, both non-neutral valence, same sign",
    "surprise ambiguity": "surprise is the gold or the predicted label",
    "both branches fail": "MLP-only and prototype-only ablations are both wrong on this utterance",
}
ORDER = {
    "iemocap": ["human disagreement", "withheld facial evidence", "context copying",
                "misleading audio", "neutral flattening", "neutral overreading",
                "happy/excited confusion", "anger/frustration confusion",
                "valence flip", "same-valence confusion", "both branches fail"],
    "meld": ["withheld facial evidence", "misleading audio", "neutral overreading",
             "surprise ambiguity", "context copying", "neutral flattening",
             "same-valence confusion", "valence flip", "both branches fail"],
}
PAPER = {
    "iemocap": {"human disagreement": 56, "withheld facial evidence": 40,
                "context copying": 38, "misleading audio": 34,
                "neutral flattening": 23, "neutral overreading": 22,
                "happy/excited confusion": 21, "anger/frustration confusion": 19,
                "valence flip": 4},
    "meld": {"withheld facial evidence": 44, "misleading audio": 41,
             "neutral overreading": 37, "surprise ambiguity": 30,
             "context copying": 20, "neutral flattening": 20,
             "same-valence confusion": 15, "valence flip": 8,
             "both branches fail": 87},
}
PAPER_ERRORS = {"iemocap": 473, "meld": 910}


def load_cond(ds, cond, seed):
    p = ROOT / f"results/procl/procl__{ds}__{VARIANT}__{cond}__seed{seed}.json"
    if not p.exists():
        return None, None
    d = json.loads(p.read_text())
    L = d["labels"]
    return [L[i] for i in d["predictions"]], [L[i] for i in d["references"]]


def load_ablate(ds, which, seed):
    p = ROOT / f"results/procl/r3__ablate__{ds}__{which}__seed{seed}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    L = d["labels"]
    return [L[i] for i in d["predictions"]]


def prev_gold(ds, recs):
    """Gold label of the preceding utterance. The dialogue file's integer codes
    are verified against each record's own gold before use, so a mis-aligned
    label map cannot reach the table."""
    src = json.loads(qual.withheld.require(
        ROOT / f"data/{ds}.test.json",
        "error_analysis/outputs/error_categories.{json,txt}", ROOT).read_text())
    labels = json.loads((ROOT / f"results/procl/procl__{ds}__{VARIANT}__{COND}__seed{SEEDS[0]}.json")
                        .read_text())["labels"]
    out, bad = [], 0
    for r in recs:
        seq = src[r["conv"]]["labels"]
        k = r["utt"]
        if labels[seq[k]] != r["gold"]:
            bad += 1
        out.append(labels[seq[k - 1]] if k > 0 else None)
    if bad:
        sys.exit(f"{ds}: dialogue label codes disagree with prompt gold on {bad} rows")
    return out


def face_supports(visual, gold):
    for m in AU_RE.finditer(visual or ""):
        au = m.group(1).strip()
        if au not in ARTIC and gold in AU_OK.get(au, ()):
            return True
    return False


def aud_arousal(audio):
    """Map the six-field prosody tercile code onto the 0..3 arousal scale."""
    a = (audio or "").lower()
    s = 0
    s += 1 if "high energy" in a else (-1 if "low energy" in a else 0)
    s += 1 if "highly expressive" in a else (-1 if "slightly expressive" in a else 0)
    s += 1 if "high-pitched" in a else (-1 if "low-pitched" in a else 0)
    return (s + 3) / 2.0


def analyse(ds, seed, recs, pg):
    pred, ref = load_cond(ds, COND, seed)
    p_ctx = load_cond(ds, CF["no_aud"], seed)[0] if CF["no_aud"] else None
    p_av = load_cond(ds, FACE_CF, seed)[0] if FACE_CF else None
    mlp = load_ablate("iemocap", "mlp_only", seed) if ds == "iemocap" else None
    proto = load_ablate("iemocap", "proto_only", seed) if ds == "iemocap" else None
    for i, r in enumerate(recs):
        if ref[i] != r["gold"]:
            sys.exit(f"{ds} row {i}: reference/gold mismatch")

    err = [i for i in range(len(recs)) if pred[i] != ref[i]]
    g, p = (lambda i: ref[i]), (lambda i: pred[i])
    cnt, strict = {}, {}

    def mark(name, fn, into=cnt):
        into[name] = sum(1 for i in err if fn(i))

    mark("withheld facial evidence", lambda i: face_supports(recs[i]["visual"], g(i)))
    mark("misleading audio",
         lambda i: abs(aud_arousal(recs[i]["audio"]) - AROUSAL[p(i)])
                   < abs(aud_arousal(recs[i]["audio"]) - AROUSAL[g(i)]))
    # stricter prediction-flip reading of the same two categories
    mark("withheld facial evidence", lambda i: bool(p_av) and p_av[i] == g(i), strict)
    mark("misleading audio", lambda i: bool(p_ctx) and p_ctx[i] == g(i), strict)

    mark("context copying", lambda i: pg[i] is not None and p(i) == pg[i] and g(i) != pg[i])
    mark("neutral flattening", lambda i: g(i) != "neutral" and p(i) == "neutral")
    mark("neutral overreading", lambda i: g(i) == "neutral" and p(i) != "neutral")
    mark("valence flip", lambda i: VAL[g(i)] * VAL[p(i)] == -1)
    mark("same-valence confusion", lambda i: VAL[g(i)] != 0 and VAL[g(i)] == VAL[p(i)])
    if ds == "iemocap":
        mark("happy/excited confusion", lambda i: {g(i), p(i)} == {"happy", "excited"})
        mark("anger/frustration confusion", lambda i: {g(i), p(i)} == {"angry", "frustrated"})
        if mlp and proto:
            mark("both branches fail", lambda i: mlp[i] != g(i) and proto[i] != g(i))
    else:
        mark("surprise ambiguity", lambda i: "surprise" in (g(i), p(i)))
    return len(err), cnt, strict


def main():
    out = {}
    for ds in ("iemocap", "meld"):
        recs = qual.load_dataset(ds)
        pg = prev_gold(ds, recs)
        per, sper, ns = {}, {}, []
        for s in SEEDS:
            n, c, sc = analyse(ds, s, recs, pg)
            ns.append(n)
            for k, v in c.items():
                per.setdefault(k, []).append(100.0 * v / n)
            for k, v in sc.items():
                sper.setdefault(k, []).append(100.0 * v / n)

        print(f"\n{'=' * 86}\n{ds.upper()}  ProCL {VARIANT}, {COND}, seeds "
              f"{'/'.join(map(str, SEEDS))}")
        print(f"errors/seed {ns}  (submitted: {PAPER_ERRORS[ds]})\n{'=' * 86}")
        print(f"{'category':31s} {'recomputed %':>14s} {'paper %':>8s} {'delta':>6s}")
        print("-" * 86)
        rows = []
        for k in ORDER[ds]:
            pa = PAPER[ds].get(k)
            ps = str(pa) if pa is not None else "-"
            if k not in per:
                print(f"{k:31s} {'NOT COMPUTABLE':>14s} {ps:>8s}")
                rows.append({"category": k, "recomputed_pct": None,
                             "paper_pct": pa, "rule": RULES[k]})
                continue
            m = st.mean(per[k])
            sd = st.stdev(per[k]) if len(per[k]) > 1 else 0.0
            dl = f"{m - pa:+.0f}" if pa is not None else "new"
            print(f"{k:31s} {m:7.1f} +/- {sd:3.1f} {ps:>8s} {dl:>6s}")
            e = {"category": k, "recomputed_pct": round(m, 1), "sd": round(sd, 1),
                 "paper_pct": pa, "rule": RULES[k]}
            if k in sper:
                e["strict_prediction_flip_pct"] = round(st.mean(sper[k]), 1)
            rows.append(e)
        out[ds] = {"condition": f"procl {VARIANT} {COND}", "seeds": SEEDS,
                   "strict_facial_counterfactual": FACE_CF,
                   "strict_facial_sense": FACE_SENSE,
                   "strict_audio_counterfactual": CF["no_aud"],
                   "errors_per_seed": ns, "paper_error_count": PAPER_ERRORS[ds],
                   "categories": rows}

    dest = ROOT / "error_analysis/outputs/error_categories.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {Path(dest).relative_to(ROOT)}")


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
    _tee = _Tee()
    with contextlib.redirect_stdout(_tee):
        main()
    _dest = ROOT / "error_analysis/outputs/error_categories.txt"
    _dest.write_text("".join(_tee.buf))
    print(f"      {_dest}")
