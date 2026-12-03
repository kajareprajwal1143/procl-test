#!/usr/bin/env python3
"""Gate: is an SPCL results dump usable for paired comparison with our runs?

Checks the dump against our own IEMOCAP/MELD test references. Exits non-zero
with a reason if anything fails, so the runner refuses to launch a 5-seed
campaign on a broken dump.
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent      # repository root
# our test-set class counts, from results/procl/*.json
EXPECT = {
    "iemocap": {"happy": 144, "sad": 245, "neutral": 384, "angry": 170,
                "excited": 299, "frustrated": 381},
    "meld": {"neutral": 1256, "surprise": 281, "fear": 50, "sadness": 208,
             "joy": 402, "disgust": 68, "anger": 345},
}
# SPCL's IEMOCAP labels are abbreviated
ALIAS = {"hap": "happy", "sad": "sad", "neu": "neutral", "ang": "angry",
         "exc": "excited", "fru": "frustrated", "happiness": "happy",
         "excitement": "excited", "anger": "angry", "frustration": "frustrated",
         "sadness": "sad"}


def main(path, task):
    p = Path(path)
    if not p.exists():
        sys.exit(f"FAIL: {p} does not exist")
    d = json.loads(p.read_text())
    pred, ref = d.get("predictions"), d.get("references")
    if not pred or not ref:
        sys.exit("FAIL: dump has no predictions/references")
    if len(pred) != len(ref):
        sys.exit(f"FAIL: {len(pred)} predictions vs {len(ref)} references")

    norm = lambda l: ALIAS.get(l, l) if task == "iemocap" else l
    rc = collections.Counter(norm(x) for x in ref)
    exp = EXPECT[task]
    print(f"  dump: {len(ref)} utterances, weighted-F1 "
          f"{d.get('metrics', {}).get('weighted_f1')}")
    print(f"  reference counts : {dict(rc)}")
    print(f"  our test counts  : {exp}")

    if set(rc) != set(exp):
        sys.exit(f"FAIL: label sets differ: dump {sorted(rc)} vs ours {sorted(exp)}")
    # allow the known one-utterance IEMOCAP difference, nothing more
    drift = {k: rc[k] - exp[k] for k in exp if rc[k] != exp[k]}
    tol = 1 if task == "iemocap" else 0
    if any(abs(v) > tol for v in drift.values()):
        sys.exit(f"FAIL: reference counts differ by more than {tol}: {drift}")
    if drift:
        print(f"  NOTE: within-tolerance difference vs our split: {drift}")

    bad = [x for x in pred if norm(x) not in exp]
    if bad:
        sys.exit(f"FAIL: {len(bad)} predictions outside the label set, e.g. {bad[:3]}")
    if len(set(pred)) < 2:
        sys.exit("FAIL: predictions are constant")
    acc = 100.0 * sum(norm(a) == norm(b) for a, b in zip(pred, ref)) / len(ref)
    print(f"  accuracy recomputed from the dump: {acc:.2f}")
    if acc < 20:
        sys.exit(f"FAIL: accuracy {acc:.2f} is implausibly low")
    print("PASS")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
