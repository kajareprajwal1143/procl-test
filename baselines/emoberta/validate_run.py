#!/usr/bin/env python3
"""Gate an EmoBERTa dump before it is trusted or a campaign is launched.

Exits non-zero on: missing fields, length disagreement, unexpected label set,
reference class counts drifting from our own test set (>1 utterance on IEMOCAP,
where EmoBERTa's 6-class split has 1622 rows against our 1623; 0 on MELD, which
matches exactly), predictions outside the label set, constant predictions, or
accuracy below 20.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # repository root

# EmoBERTa label names -> ours
MAP = {"IEMOCAP": {"neutral": "neutral", "frustration": "frustrated", "sadness": "sad",
                   "anger": "angry", "excited": "excited", "happiness": "happy"},
       "MELD": {k: k for k in ("neutral", "joy", "surprise", "anger",
                               "sadness", "disgust", "fear")}}
TOL = {"iemocap": 1, "meld": 0}


def our_counts(ds):
    p = ROOT / f"results/procl/procl__{ds}__adapted_proto__ctx_aud_vis__seed42.json"
    d = json.loads(p.read_text())
    labels = d["labels"]
    return Counter(labels[i] for i in d["references"])


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def main():
    if len(sys.argv) != 2:
        fail("usage: validate_run.py <dump.json>")
    f = Path(sys.argv[1])
    if not f.exists():
        fail(f"dump does not exist: {f}")
    d = json.loads(f.read_text())
    ds = d.get("task", "")
    if ds not in TOL:
        fail(f"unknown task {ds!r}")
    DS = ds.upper()

    for k in ("predictions", "references", "uttids"):
        if not d.get(k):
            fail(f"missing or empty {k}")
    n = len(d["references"])
    if not (len(d["predictions"]) == len(d["uttids"]) == n):
        fail(f"length mismatch: preds={len(d['predictions'])} "
             f"refs={n} uttids={len(d['uttids'])}")
    if len(set(d["uttids"])) != n:
        fail(f"utterance ids are not unique ({len(set(d['uttids']))} distinct of {n})")

    want = set(MAP[DS])
    got_ref, got_pred = set(d["references"]), set(d["predictions"])
    if not got_ref <= want:
        fail(f"references carry unexpected labels: {sorted(got_ref - want)}")
    if not got_pred <= want:
        fail(f"predictions outside the label set: {sorted(got_pred - want)}")
    if len(got_pred) == 1:
        fail(f"predictions are constant ({got_pred.pop()}) -- the model collapsed")

    ours = our_counts(ds)
    theirs = Counter(MAP[DS][x] for x in d["references"])
    drift = {k: theirs.get(k, 0) - ours.get(k, 0)
             for k in set(ours) | set(theirs)
             if abs(theirs.get(k, 0) - ours.get(k, 0)) > TOL[ds]}
    if drift:
        fail(f"reference counts drift beyond tolerance {TOL[ds]}: {drift}\n"
             f"      ours={dict(sorted(ours.items()))}\n"
             f"      dump={dict(sorted(theirs.items()))}")

    acc = 100.0 * sum(p == r for p, r in zip(d["predictions"], d["references"])) / n
    if acc < 20:
        fail(f"accuracy {acc:.2f} below floor 20 -- run is degenerate")

    wf1 = 100 * d["metrics"]["weighted_f1"]
    pub = d.get("published_for_this_config")
    print(f"PASS: {d['run_tag']}  n={n}  W-F1={wf1:.2f}  acc={acc:.2f}"
          + (f"  (published for this config: {pub})" if pub else ""))
    print(f"      reference counts match ours within {TOL[ds]}: "
          f"{dict(sorted(theirs.items()))}")


if __name__ == "__main__":
    main()
