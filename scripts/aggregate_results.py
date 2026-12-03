#!/usr/bin/env python3
"""Aggregate the five-seed runs into mean +/- std tables with significance tests.

Reports the three things the paper's claims rest on:
  * means and standard deviations over seeds (Tables 2, 3, 5)
  * Macro-F1 and per-class F1/recall, especially on MELD
  * significance testing on the main comparisons
"""
import argparse
import json
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

PAPER_ROW_NAMES = {
    ("frozen_head", "target"):      "ProCL: target, frozen",
    ("frozen_head", "ctx"):         "ProCL: context, frozen",
    ("frozen_head", "ctx_vis"):     "ProCL: context + V, frozen",
    ("frozen_head", "ctx_aud"):     "ProCL: context + A, frozen",
    ("frozen_head", "ctx_aud_vis"): "ProCL: context + A/V, frozen",
    ("frozen_proto", "ctx_aud_vis"):  "ProCL + prototypes",
    ("adapted", "ctx_aud_vis"):       "ProCL + adaptation",
    ("adapted_proto", "ctx_aud_vis"): "ProCL + adaptation + prototypes",
    ("adapted_proto", "target"):      "Input: target only",
    ("adapted_proto", "ctx"):         "Input: context",
    ("adapted_proto", "ctx_vis"):     "Input: context + visual",
    ("adapted_proto", "ctx_aud"):     "Input: context + audio",
}

# Comparisons the paper's conclusions rest on.
KEY_COMPARISONS = [
    (("adapted_proto", "ctx_aud"), ("adapted_proto", "ctx_aud_vis"), "audio alone vs audio+visual"),
    (("adapted_proto", "ctx_aud"), ("adapted_proto", "ctx"),         "audio adds over context"),
    (("adapted_proto", "ctx"),     ("adapted_proto", "target"),      "context adds over target"),
    (("adapted_proto", "ctx_vis"), ("adapted_proto", "ctx"),         "visual adds over context"),
    (("adapted_proto", "ctx_aud_vis"), ("frozen_head", "ctx_aud_vis"), "adaptation+prototypes vs head only"),
    (("adapted", "ctx_aud_vis"),   ("frozen_head", "ctx_aud_vis"),   "adaptation alone vs head only"),
    (("frozen_proto", "ctx_aud_vis"), ("frozen_head", "ctx_aud_vis"), "prototypes alone vs head only"),
]


# Optional restriction to a subset of seeds, set by --seeds. Empty = use every
# seed found on disk, which is the default and the behaviour before this flag.
SEED_FILTER: set = set()


def spread_label() -> str:
    """How the numbers are aggregated, for table headers."""
    if len(SEED_FILTER) == 1:
        return f"seed {next(iter(SEED_FILTER))} only"
    if SEED_FILTER:
        return "seeds " + ",".join(str(x) for x in sorted(SEED_FILTER))
    return "mean±std over seeds"


def _keep(seed) -> bool:
    if not SEED_FILTER:
        return True
    return int(str(seed).replace("seed", "")) in SEED_FILTER


def load_procl(results_dir: Path):
    runs = defaultdict(list)
    for path in sorted(results_dir.glob("procl__*.json")):
        if "__valid" in path.name:
            continue
        _, ds, learning, inp, seed = path.stem.split("__")
        if not _keep(seed):
            continue
        payload = json.loads(path.read_text())
        runs[(ds, learning, inp)].append(payload)
    return runs


def ms(values):
    arr = np.asarray(values, dtype=float) * 100.0
    if len(arr) == 1:
        return f"{arr.mean():.2f}", arr.mean(), 0.0
    return f"{arr.mean():.2f}±{arr.std(ddof=1):.2f}", arr.mean(), arr.std(ddof=1)


def mcnemar(pred_a, pred_b, ref):
    """Exact McNemar test on paired predictions from two systems."""
    from scipy.stats import binomtest
    a = np.asarray(pred_a) == np.asarray(ref)
    b = np.asarray(pred_b) == np.asarray(ref)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return binomtest(n01, n01 + n10, 0.5).pvalue, n01, n10


GEN_ROW_NAMES = {
    "text":    "Ours, reproduced text model",
    "aud":     "Ours, audio descriptors",
    "vis":     "Ours, visual descriptors",
    "aud_vis": "Ours, A/V descriptors",
}


def load_generative(gen_dir: Path):
    """Collect generative (Table 2) runs from checkpoints_gen/<tag>/."""
    runs = defaultdict(list)
    for res in sorted(gen_dir.glob("gen__*/all_phase_test_results.json")):
        tag = res.parent.name
        _, ds, variant, seed = tag.split("__")
        if not _keep(seed):
            continue
        payload = json.loads(res.read_text())
        # the final full-finetune phase is the reported number
        phase = payload.get("final_full") or list(payload.values())[-1]
        metrics = {k.split("_", 1)[1] if "_" in k else k: v for k, v in phase.items()}
        entry = {
            "seed": int(seed.replace("seed", "")),
            "accuracy": _pick(metrics, "accuracy"),
            "weighted_f1": _pick(metrics, "weighted-f1"),
            "macro_f1": _pick(metrics, "macro-f1"),
            "preds": None,
            "refs": None,
        }
        detail = sorted(res.parent.glob("result_test_final_full_step-*.json"))
        if detail:
            d = json.loads(detail[-1].read_text()).get("detail_pred", [])
            if d:
                entry["preds"] = [row[0] for row in d]
                entry["refs"] = [row[1] for row in d]
        runs[(ds, variant)].append(entry)
    return runs


def _pick(metrics: dict, key: str):
    for k, v in metrics.items():
        if k.endswith(key):
            return v
    return None


def report_generative(gen_dir: Path, summary: dict, lines: list):
    runs = load_generative(gen_dir)
    if not runs:
        return
    for ds in ["iemocap", "meld"]:
        keys = [k for k in runs if k[0] == ds]
        if not keys:
            continue
        lines.append(f"\n{'='*104}\nGENERATIVE (Table 2) — {ds.upper()}  ({spread_label()})\n{'='*104}")
        lines.append(f"{'Row':<36} {'n':>2} {'Acc.':>14} {'W-F1':>14} {'Macro-F1':>14}")
        lines.append("-" * 104)
        for variant in ["text", "aud", "vis", "aud_vis"]:
            entries = runs.get((ds, variant))
            if not entries:
                continue
            name = GEN_ROW_NAMES.get(variant, variant)
            acc_s, acc_m, acc_sd = ms([e["accuracy"] for e in entries])
            wf1_s, wf1_m, wf1_sd = ms([e["weighted_f1"] for e in entries])
            mf1_s, mf1_m, mf1_sd = ms([e["macro_f1"] for e in entries])
            lines.append(f"{name:<36} {len(entries):>2} {acc_s:>14} {wf1_s:>14} {mf1_s:>14}")
            summary[f"{ds}|generative|{variant}"] = {
                "n_seeds": len(entries),
                "seeds": sorted(e["seed"] for e in entries),
                "accuracy": {"mean": acc_m, "std": acc_sd},
                "weighted_f1": {"mean": wf1_m, "std": wf1_sd},
                "macro_f1": {"mean": mf1_m, "std": mf1_sd},
            }
        # modality cues vs the reproduced text model
        base = runs.get((ds, "text"))
        if base:
            lines.append("\n  Significance vs reproduced text model (exact McNemar, per seed):")
            for variant in ["aud", "vis", "aud_vis"]:
                other = runs.get((ds, variant))
                if not other:
                    continue
                by_a = {e["seed"]: e for e in base}
                by_b = {e["seed"]: e for e in other}
                shared = [s for s in sorted(set(by_a) & set(by_b))
                          if by_a[s]["preds"] and by_b[s]["preds"]]
                if not shared:
                    continue
                ps = [mcnemar(by_a[s]["preds"], by_b[s]["preds"], by_a[s]["refs"])[0] for s in shared]
                d = (np.mean([by_b[s]["weighted_f1"] for s in shared])
                     - np.mean([by_a[s]["weighted_f1"] for s in shared])) * 100
                flag = "sig" if max(ps) < 0.05 else ("mixed" if min(ps) < 0.05 else "n.s.")
                lines.append(f"    {GEN_ROW_NAMES[variant]:<42} dW-F1={d:+6.2f}  "
                             f"p={['%.4f' % p for p in ps]}  [{flag}]")



def paired_bootstrap(pred_a, pred_b, ref, metric="weighted_f1", n_boot=10000, seed=0):
    """Paired bootstrap over utterances, as promised in C1.

    Resamples utterance indices with replacement and recomputes both systems on the
    same resample, so the pairing is preserved. Returns the one-sided p-value for
    "B is no better than A" together with the observed delta.
    """
    from sklearn.metrics import f1_score, accuracy_score
    rng = np.random.default_rng(seed)
    a, b, r = np.asarray(pred_a), np.asarray(pred_b), np.asarray(ref)
    labs = sorted(set(r.tolist()))

    def score(pred, idx):
        if metric == "accuracy":
            return accuracy_score(r[idx], pred[idx])
        avg = "macro" if metric == "macro_f1" else "weighted"
        return f1_score(r[idx], pred[idx], labels=labs, average=avg, zero_division=0)

    full = np.arange(len(r))
    observed = score(b, full) - score(a, full)
    wins = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(r), len(r))
        if score(b, idx) - score(a, idx) <= 0:
            wins += 1
    return (wins + 1) / (n_boot + 1), observed * 100.0


def load_tagged(results_dir: Path, prefix: str):
    """Load ProCL-style results whose tags are not the main matrix's 5-field form."""
    runs = defaultdict(list)
    for path in sorted(results_dir.glob(f"{prefix}__*.json")):
        if "__valid" in path.name:
            continue
        parts = path.stem.split("__")
        seed = parts[-1]
        if not _keep(seed):
            continue
        arm = "__".join(parts[1:-1])
        runs[arm].append(json.loads(path.read_text()))
    return runs


def _fmt_row(name, payloads, width=46):
    acc_s = ms([p["metrics"]["accuracy"] for p in payloads])[0]
    wf1_s = ms([p["metrics"]["weighted_f1"] for p in payloads])[0]
    mf1_s = ms([p["metrics"]["macro_f1"] for p in payloads])[0]
    return f"{name:<{width}} {len(payloads):>2} {acc_s:>14} {wf1_s:>14} {mf1_s:>14}"


def report_c2(results_dir: Path, gen_dir: Path, summary: dict, lines: list):
    """C2: the input-swap 2x2, ProCL vs generative under matched inputs."""
    procl = load_tagged(results_dir, "c2")
    gen = {}
    for res in sorted(gen_dir.glob("c2__gen__*/all_phase_test_results.json")):
        parts = res.parent.name.split("__")
        if not _keep(parts[-1]):
            continue
        gen.setdefault(f"{parts[2]}__{parts[3]}", []).append(
            json.loads(res.read_text()).get("final_full", {}))
    for res in sorted(gen_dir.glob("gen__*__aud_vis__seed*/all_phase_test_results.json")):
        parts = res.parent.name.split("__")
        if not _keep(parts[-1]):
            continue
        gen.setdefault(f"{parts[1]}__fullprompt", []).append(
            json.loads(res.read_text()).get("final_full", {}))
    if not procl and not gen:
        return
    lines.append(f"\n{'='*104}\nC2  input-swap 2x2  (W-F1, {spread_label()})\n{'='*104}")
    for ds in ["iemocap", "meld"]:
        lines.append(f"\n  {ds.upper()}")
        lines.append(f"  {'input':<34} {'ProCL':>22} {'generative':>22}")
        for inp, p_arm, g_arm in [("reduced (ctx+audio+visual)", f"procl__{ds}__reduced", f"{ds}__reduced"),
                                  ("full PRC-Emo prompt", f"procl__{ds}__full", f"{ds}__fullprompt")]:
            pv = procl.get(p_arm, [])
            gv = [g for g in gen.get(g_arm, []) if g]
            ps = ms([x["metrics"]["weighted_f1"] for x in pv])[0] if pv else "running"
            gs = ms([x["test_final_full_weighted-f1"] for x in gv])[0] if gv else "running"
            lines.append(f"  {inp:<34} {ps:>22} {gs:>22}")
            summary[f"c2|{ds}|{inp}"] = {"procl": ps, "generative": gs,
                                         "n_procl": len(pv), "n_gen": len(gv)}


def report_r3(results_dir: Path, summary: dict, lines: list, base_runs):
    """R3: one-component-at-a-time ablation of the full ProCL configuration."""
    runs = load_tagged(results_dir, "r3")
    if not runs:
        return
    lines.append(f"\n{'='*104}\nR3  component ablation (IEMOCAP, context+audio+visual, one change per row)\n{'='*104}")
    lines.append(f"{'Row':<46} {'n':>2} {'Acc.':>14} {'W-F1':>14} {'Macro-F1':>14}")
    lines.append("-" * 104)
    full = base_runs.get(("iemocap", "adapted_proto", "ctx_aud_vis"), [])
    if full:
        lines.append(_fmt_row("Full ProCL (reference)", full))
    pretty = {"ablate__iemocap__no_supcon": "- supervised contrastive loss",
              "ablate__iemocap__no_membank": "- class-balanced memory bank",
              "ablate__iemocap__no_proto_loss": "- prototype contrastive loss",
              "ablate__iemocap__mlp_only": "- fusion (classifier only)",
              "ablate__iemocap__proto_only": "- fusion (prototypes only)"}
    for arm in sorted(runs):
        payloads = runs[arm]
        name = pretty.get(arm, arm)
        lines.append(_fmt_row(name, payloads))
        summary[f"r3|{arm}"] = {"n_seeds": len(payloads),
                                "weighted_f1_mean": ms([p["metrics"]["weighted_f1"] for p in payloads])[1]}
        if full:
            shared = sorted({p["seed"] for p in payloads} & {p["seed"] for p in full})
            by_a = {p["seed"]: p for p in full}
            by_b = {p["seed"]: p for p in payloads}
            for sd in shared[:1]:
                mp, _, _ = mcnemar(by_a[sd]["predictions"], by_b[sd]["predictions"], by_a[sd]["references"])
                bp, dlt = paired_bootstrap(by_b[sd]["predictions"], by_a[sd]["predictions"],
                                           by_a[sd]["references"], n_boot=2000)
                lines.append(f"{'':<46}    seed {sd}: removing this costs {-dlt:+.2f} W-F1 "
                             f"(McNemar p={mp:.4f}, bootstrap p={bp:.4f})")


def report_c3(results_dir: Path, gen_dir: Path, summary: dict, lines: list, base_runs):
    """C3: headline configurations with speech-related mouth Action Units removed."""
    runs = load_tagged(results_dir, "c3")
    gruns = defaultdict(list)
    for res in sorted(gen_dir.glob("c3__gen__*/all_phase_test_results.json")):
        if not _keep(res.parent.name.split("__")[-1]):
            continue
        gruns["gen"].append(json.loads(res.read_text()).get("final_full", {}))
    if not runs and not gruns:
        return
    lines.append(f"\n{'='*104}\nC3  mouth Action Units removed (IEMOCAP; AU10/AU25/AU26, 34.5% of detected units)\n{'='*104}")
    lines.append(f"{'Row':<46} {'n':>2} {'Acc.':>14} {'W-F1':>14} {'Macro-F1':>14}")
    lines.append("-" * 104)
    full = base_runs.get(("iemocap", "adapted_proto", "ctx_aud_vis"), [])
    if full:
        lines.append(_fmt_row("ProCL, all Action Units (reference)", full))
    for arm in sorted(runs):
        lines.append(_fmt_row("ProCL, mouth units removed", runs[arm]))
        summary[f"c3|{arm}"] = {"n_seeds": len(runs[arm])}
    gv = [g for g in gruns["gen"] if g]
    if gv:
        wf = ms([g["test_final_full_weighted-f1"] for g in gv])[0]
        lines.append(f"{'Generative, mouth units removed':<46} {len(gv):>2} "
                     f"{ms([g['test_final_full_accuracy'] for g in gv])[0]:>14} {wf:>14} "
                     f"{ms([g['test_final_full_macro-f1'] for g in gv])[0]:>14}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results/procl"))
    ap.add_argument("--gen-results", default=str(ROOT / "checkpoints_gen"
                                             if (ROOT / "checkpoints_gen").is_dir()
                                             else ROOT / "results/generative"))
    ap.add_argument("--out", default=str(ROOT / "results/summary"))
    ap.add_argument("--seeds", default="",
                    help="comma-separated seeds to restrict to, e.g. 42; "
                         "default is every seed present on disk")
    ap.add_argument("--stem", default="summary",
                    help="output filename stem (default: summary)")
    args = ap.parse_args()

    global SEED_FILTER
    if args.seeds.strip():
        SEED_FILTER = {int(x) for x in args.seeds.split(",") if x.strip()}
        print(f"restricting to seeds {sorted(SEED_FILTER)}")

    runs = load_procl(Path(args.results))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not runs:
        print("no ProCL result files found yet")

    summary = {}
    lines = []
    for ds in ["iemocap", "meld"]:
        keys = [k for k in runs if k[0] == ds]
        if not keys:
            continue
        lines.append(f"\n{'='*104}\n{ds.upper()}  ({spread_label()})\n{'='*104}")
        lines.append(f"{'Row':<36} {'n':>2} {'Acc.':>14} {'W-F1':>14} {'Macro-F1':>14}")
        lines.append("-" * 104)
        order = sorted(keys, key=lambda k: (k[1], k[2]))
        for key in order:
            payloads = runs[key]
            name = PAPER_ROW_NAMES.get((key[1], key[2]), f"{key[1]}/{key[2]}")
            acc_s, acc_m, acc_sd = ms([p["metrics"]["accuracy"] for p in payloads])
            wf1_s, wf1_m, wf1_sd = ms([p["metrics"]["weighted_f1"] for p in payloads])
            mf1_s, mf1_m, mf1_sd = ms([p["metrics"]["macro_f1"] for p in payloads])
            lines.append(f"{name:<36} {len(payloads):>2} {acc_s:>14} {wf1_s:>14} {mf1_s:>14}")
            summary[f"{ds}|{key[1]}|{key[2]}"] = {
                "n_seeds": len(payloads),
                "seeds": sorted(p["seed"] for p in payloads),
                "accuracy": {"mean": acc_m, "std": acc_sd},
                "weighted_f1": {"mean": wf1_m, "std": wf1_sd},
                "macro_f1": {"mean": mf1_m, "std": mf1_sd},
                "per_class": {
                    label: {
                        "f1": {"mean": float(np.mean([p["per_class"][label]["f1"] for p in payloads]) * 100),
                               "std": float(np.std([p["per_class"][label]["f1"] for p in payloads], ddof=1) * 100) if len(payloads) > 1 else 0.0},
                        "recall": {"mean": float(np.mean([p["per_class"][label]["recall"] for p in payloads]) * 100),
                                   "std": float(np.std([p["per_class"][label]["recall"] for p in payloads], ddof=1) * 100) if len(payloads) > 1 else 0.0},
                        "support": payloads[0]["per_class"][label]["support"],
                    }
                    for label in payloads[0]["labels"]
                },
            }

        # Per-class breakdown: Macro-F1 and per-class F1 / recall
        head = [k for k in order if (k[1], k[2]) == ("adapted_proto", "ctx_aud")]
        if head:
            payloads = runs[head[0]]
            lines.append(f"\n  Per-class, headline config (adapted + prototypes, context + audio), n={len(payloads)}:")
            lines.append(f"  {'class':<12} {'support':>8} {'F1':>14} {'recall':>14}")
            for label in payloads[0]["labels"]:
                f1_s, _, _ = ms([p["per_class"][label]["f1"] for p in payloads])
                rc_s, _, _ = ms([p["per_class"][label]["recall"] for p in payloads])
                sup = payloads[0]["per_class"][label]["support"]
                lines.append(f"  {label:<12} {sup:>8} {f1_s:>14} {rc_s:>14}")

        # Significance tests
        lines.append(f"\n  Significance (exact McNemar on paired test predictions, per seed):")
        for ka, kb, desc in KEY_COMPARISONS:
            ra, rb = runs.get((ds,) + ka), runs.get((ds,) + kb)
            if not ra or not rb:
                continue
            by_seed_a = {p["seed"]: p for p in ra}
            by_seed_b = {p["seed"]: p for p in rb}
            shared = sorted(set(by_seed_a) & set(by_seed_b))
            if not shared:
                continue
            ps = []
            for sd in shared:
                pa, pb = by_seed_a[sd], by_seed_b[sd]
                p, n01, n10 = mcnemar(pa["predictions"], pb["predictions"], pa["references"])
                ps.append(p)
            d_wf1 = (np.mean([by_seed_a[s]["metrics"]["weighted_f1"] for s in shared])
                     - np.mean([by_seed_b[s]["metrics"]["weighted_f1"] for s in shared])) * 100
            flag = "sig" if max(ps) < 0.05 else ("mixed" if min(ps) < 0.05 else "n.s.")
            lines.append(f"    {desc:<42} dW-F1={d_wf1:+6.2f}  p={['%.4f' % p for p in ps]}  [{flag}]")
            summary[f"{ds}|test|{desc}"] = {
                "delta_weighted_f1": d_wf1, "p_values": ps, "seeds": shared, "verdict": flag}

    report_generative(Path(args.gen_results), summary, lines)
    report_c2(Path(args.results), Path(args.gen_results), summary, lines)
    report_r3(Path(args.results), summary, lines, runs)
    report_c3(Path(args.results), Path(args.gen_results), summary, lines, runs)

    text = "\n".join(lines)
    print(text)
    (out_dir / f"{args.stem}.txt").write_text(text + "\n")
    (out_dir / f"{args.stem}.json").write_text(json.dumps(summary, indent=2))
    _r = lambda p: p.relative_to(ROOT) if ROOT in p.parents else p
    print(f"\nwrote {_r(out_dir / (args.stem + '.txt'))} and {_r(out_dir / (args.stem + '.json'))}")


if __name__ == "__main__":
    main()
