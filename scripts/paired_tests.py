#!/usr/bin/env python
"""Paired significance tests between ProCL and generative runs on a shared test set.

Both routes are evaluated on the same utterances but emit them in different orders,
so predictions are first mapped back onto source-file order via align_predictions
(verified by checking every aligned row's reference against the source gold label).

Tests: exact McNemar on discordant pairs + paired bootstrap over utterances for W-F1.
Writes results/summary/c2_paired.json.
"""
import os, sys, json, argparse
from pathlib import Path

# The matrices here are tiny, but this script runs alongside four training jobs,
# where a multi-threaded BLAS spends its time spin-waiting for cores it cannot
# get: measured 8m08s wall (35s user, 9m35s sys) against 3.1s single-threaded.
# Set before numpy is imported, so it holds however the script is launched.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_predictions import src_keys, gen_aligned, ROOT


MIN_ALIGN = 0.95  # see the guard in main()


def _wf1_from_conf(conf):
    """Weighted F1 from a KxK confusion matrix (rows=ref, cols=pred)."""
    tp = np.diagonal(conf, axis1=-2, axis2=-1).astype(float)
    sup = conf.sum(-1).astype(float)
    pred = conf.sum(-2).astype(float)
    denom = sup + pred
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    n = sup.sum(-1, keepdims=True)
    return (f1 * sup).sum(-1) / np.where(n.squeeze(-1) > 0, n.squeeze(-1), 1)


def boot_wf1(a, b, r, labels, n_boot=10000, seed=0):
    """Paired bootstrap over utterances; a, b, r are integer label codes.

    Resampling N utterances with replacement only ever enters the statistic
    through how many utterances of each distinct (reference, pred_A, pred_B)
    combination were drawn, and there are at most a few hundred such
    combinations against thousands of utterances. So the bootstrap is drawn as
    one multinomial over the distinct combinations rather than as N index draws
    per resample -- identical in distribution, but it turns a Python loop over
    n_boot resamples into two matrix products. This matters because the queue
    reruns this script after every finished run, alongside four training jobs.
    """
    K = len(labels)
    rng = np.random.default_rng(seed)
    N = len(r)
    ca_code = r * K + a
    cb_code = r * K + b
    # distinct (A-cell, B-cell) combinations and how often each occurs
    pair = ca_code.astype(np.int64) * (K * K) + cb_code.astype(np.int64)
    uniq, inv, cnt = np.unique(pair, return_inverse=True, return_counts=True)
    ua = (uniq // (K * K)).astype(np.intp)
    ub = (uniq % (K * K)).astype(np.intp)
    J = len(uniq)
    # draws[t, j] = how many utterances of combination j landed in resample t
    draws = rng.multinomial(N, cnt / N, size=n_boot).astype(np.float64)
    # scatter each combination's count into its A and B confusion cells
    SA = np.zeros((J, K * K)); SA[np.arange(J), ua] = 1.0
    SB = np.zeros((J, K * K)); SB[np.arange(J), ub] = 1.0
    confs_a = (draws @ SA).reshape(n_boot, K, K)
    confs_b = (draws @ SB).reshape(n_boot, K, K)
    d = _wf1_from_conf(confs_a) - _wf1_from_conf(confs_b)
    obs = (_wf1_from_conf(np.bincount(ca_code, minlength=K * K).reshape(K, K))
           - _wf1_from_conf(np.bincount(cb_code, minlength=K * K).reshape(K, K)))
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0)
    return float(obs) * 100, float(lo) * 100, float(hi) * 100, float(p)


def mcnemar(a, b, r):
    n01 = int(np.sum((a == r) & (b != r)))
    n10 = int(np.sum((a != r) & (b == r)))
    n = n01 + n10
    return n01, n10, (float(binomtest(n01, n, 0.5).pvalue) if n else 1.0)


def load_procl(tag):
    p = ROOT / f"results/procl/{tag}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    lab = d["labels"]
    return [lab[i] for i in d["predictions"]]


SEEDS = (42,)          # the seed the paper reports; --seeds takes more
PRIMARY_SEED = 42  # keys without a seed suffix stay on this seed, so documents
                   # written against the single-seed run keep resolving


def comparisons(ds, seed):
    return [("matched_reduced", "Matched reduced input (ctx+audio+visual): ProCL vs generative",
             ("p", f"c2__procl__{ds}__reduced__seed{seed}"), ("g", f"c2__gen__{ds}__reduced__seed{seed}")),
            ("matched_full", "Matched full PRC-Emo prompt: ProCL vs generative",
             ("p", f"c2__procl__{ds}__full__seed{seed}"), ("g", f"gen__{ds}__aud_vis__seed{seed}")),
            ("procl_input_effect", "ProCL input effect: reduced minus full",
             ("p", f"c2__procl__{ds}__reduced__seed{seed}"), ("p", f"c2__procl__{ds}__full__seed{seed}")),
            ("gen_input_effect", "Generative input effect: full minus reduced",
             ("g", f"gen__{ds}__aud_vis__seed{seed}"), ("g", f"c2__gen__{ds}__reduced__seed{seed}"))]


def run_one(gold, A, B, name, ta, tb, n_boot):
    """One paired comparison. Returns (record, report lines)."""
    if A is None or B is None:
        missing = ta if A is None else tb
        return ({"status": "pending", "missing": missing},
                [f"\n{name}\n  PENDING: {missing} not finished"])
    ix = [i for i in range(len(gold)) if A[i] is not None and B[i] is not None]
    # A paired test on a subset is only trustworthy if the subset is nearly the
    # whole test set. Alignment silently losing utterances (e.g. a
    # punctuation-encoding mismatch) would otherwise produce a confident verdict
    # on a biased sample, so refuse below 95%.
    rate = len(ix) / len(gold)
    if rate < MIN_ALIGN:
        return ({"status": "low_alignment", "n_paired": len(ix), "n_total": len(gold),
                 "align_rate": rate, "a": ta, "b": tb},
                [f"\n{name}\n  REFUSED: only {len(ix)}/{len(gold)} ({rate:.1%}) "
                 f"utterances aligned; a verdict on this subset would not be trustworthy."])
    labels = sorted(set(gold))
    code = {l: i for i, l in enumerate(labels)}
    a = np.array([code.get(A[i], -1) for i in ix])
    b = np.array([code.get(B[i], -1) for i in ix])
    r = np.array([code[gold[i]] for i in ix])
    # unparseable generations become their own bucket, never silently correct
    a[a < 0] = len(labels); b[b < 0] = len(labels)
    labels_ext = labels + ["<invalid>"]
    n01, n10, pmc = mcnemar(a, b, r)
    o, lo, hi, pb = boot_wf1(a, b, r, labels_ext, n_boot)
    acc_a = float((a == r).mean()) * 100
    acc_b = float((b == r).mean()) * 100
    K = len(labels_ext)
    wa = float(_wf1_from_conf(np.bincount(r * K + a, minlength=K * K).reshape(K, K))) * 100
    wb = float(_wf1_from_conf(np.bincount(r * K + b, minlength=K * K).reshape(K, K))) * 100
    rec = {"status": "ok", "n_paired": len(ix), "n_total": len(gold), "align_rate": rate,
           "a": ta, "b": tb, "acc_a": acc_a, "acc_b": acc_b, "wf1_a": wa, "wf1_b": wb,
           "mcnemar_n01": n01, "mcnemar_n10": n10, "mcnemar_p": pmc,
           "boot_delta_wf1": o, "boot_ci_lo": lo, "boot_ci_hi": hi, "boot_p": pb,
           "significant": bool(pmc < 0.05)}
    return (rec, [f"\n{name}   (n={len(ix)} paired)",
                  f"  A {ta:<44} acc={acc_a:.2f}  W-F1={wa:.2f}",
                  f"  B {tb:<44} acc={acc_b:.2f}  W-F1={wb:.2f}",
                  f"  McNemar exact: A-only-correct={n01}  B-only-correct={n10}  p={pmc:.4g}",
                  f"  Bootstrap dW-F1 = {o:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p={pb:.4g}",
                  f"  => {'SIGNIFICANT' if pmc < 0.05 else 'NOT significant'} (McNemar, alpha=0.05)"])


def across_seeds(per_seed):
    """Summarise one comparison over the seeds that finished.

    Seed variance is what matters here, so the summary reports
    the spread of the effect and whether the seeds agree in SIGN -- a mean that
    hides a sign flip would be worse than no summary at all.
    """
    ok = {sd: r for sd, r in per_seed.items() if r.get("status") == "ok"}
    if not ok:
        return {"status": "pending", "n_seeds": 0}
    d = np.array([r["boot_delta_wf1"] for r in ok.values()], dtype=float)
    ps = [r["mcnemar_p"] for r in ok.values()]
    signs = {int(np.sign(x)) for x in d if x != 0}
    return {"status": "ok", "n_seeds": len(ok), "seeds": sorted(ok),
            # kept unrounded so the per-seed list and the mean below it are
            # formatted from the same numbers
            "deltas_wf1": [float(x) for x in d],
            "mean_delta_wf1": float(d.mean()),
            "std_delta_wf1": float(d.std(ddof=1)) if len(d) > 1 else None,
            "mcnemar_p_per_seed": [float(x) for x in ps],
            "n_significant": int(sum(x < 0.05 for x in ps)),
            "sign_consistent": bool(len(signs) <= 1),
            "complete": len(ok) == len(SEEDS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["iemocap", "meld"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    out, lines = {}, []
    done = []
    for ds in args.datasets:
        try:
            keys, gold = src_keys(ds)
        except FileNotFoundError:
            continue
        done.append(ds)
        cache = {}

        def get(kind, tag):
            if tag in cache:
                return cache[tag]
            v = load_procl(tag) if kind == "p" else (
                lambda o: [x[0] if x else None for x in o] if o else None)(gen_aligned(tag, keys, gold)[0])
            cache[tag] = v
            return v

        collected = {}
        for seed in args.seeds:
            lines.append(f"\n{'='*96}\nC2 paired significance tests - {ds.upper()}, seed {seed}\n{'='*96}")
            for key, name, (ka, ta), (kb, tb) in comparisons(ds, seed):
                rec, rep = run_one(gold, get(ka, ta), get(kb, tb), name, ta, tb, args.n_boot)
                out[f"{ds}|{key}|seed{seed}"] = rec
                if seed == PRIMARY_SEED:
                    out[f"{ds}|{key}"] = rec
                collected.setdefault(key, {})[seed] = rec
                lines += rep

        lines.append(f"\n{'='*96}\nAcross seeds - {ds.upper()}\n{'='*96}")
        for key, per_seed in collected.items():
            agg = across_seeds(per_seed)
            out[f"{ds}|{key}|across_seeds"] = agg
            if agg["status"] != "ok":
                lines.append(f"\n{key}: no seed finished yet")
                continue
            sd = f" +/- {agg['std_delta_wf1']:.2f}" if agg["std_delta_wf1"] is not None else ""
            lines += [f"\n{key}  ({agg['n_seeds']}/{len(SEEDS)} seeds"
                      f"{'' if agg['complete'] else ', INCOMPLETE'})",
                      f"  dW-F1 per seed {agg['seeds']}: "
                      + ", ".join(f"{x:+.2f}" for x in agg["deltas_wf1"]),
                      f"  mean dW-F1 = {agg['mean_delta_wf1']:+.2f}{sd}",
                      f"  McNemar p<0.05 in {agg['n_significant']}/{agg['n_seeds']} seeds; "
                      f"sign {'consistent' if agg['sign_consistent'] else 'FLIPS ACROSS SEEDS'}"]

    txt = "\n".join(lines)
    print(txt)
    d = ROOT / "results/summary"
    d.mkdir(parents=True, exist_ok=True)
    # A partial run -- one dataset, or a subset of the seeds -- is written under a
    # tagged name, so it can never overwrite the complete committed artifact that
    # the paper's numbers come from. Same guard as cohort_baselines.py's seed tag.
    full = sorted(done) == ["iemocap", "meld"] and sorted(args.seeds) == sorted(SEEDS)
    stem = "c2_paired" if full else "c2_paired_" + "_".join(
        done + ([f"seed{s}" for s in args.seeds] if sorted(args.seeds) != sorted(SEEDS) else []))
    (d / f"{stem}.json").write_text(json.dumps(out, indent=2))
    (d / f"{stem}.txt").write_text(txt)
    rel = (d / f"{stem}.json").relative_to(ROOT)
    print(f"\nwrote {rel}" + ("" if full else
          f"\n  (partial run: {', '.join(done) or 'no dataset'} -- the complete "
          f"results/summary/c2_paired.json is left untouched)"))


if __name__ == "__main__":
    main()
