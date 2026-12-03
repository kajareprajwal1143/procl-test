#!/usr/bin/env python3
"""Every table of the submitted paper, recomputed on seed 42 alone.

Tables 1-10 of the submission PDF, same rows and same column
layout, with our own numbers replaced by their seed-42 values. Rows quoting other
authors' published systems are constants copied from the paper and are marked as
such -- they have no seed and are not recomputed.

Where the paper reports "mean±std over three seeds" a single seed has no spread,
so values print bare. Table 6 changes shape: the paper gives three per-seed
McNemar p-values and an "established in every seed" column, which at one seed
becomes a single p and a plain p<0.05 verdict.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import importlib.util
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = int(os.environ.get("PROCL_SEEDS", "42").split(",")[0])
PROCL = ROOT / "results/procl"
GEN = ROOT / "checkpoints_gen" if (ROOT / "checkpoints_gen").is_dir() else ROOT / "results/generative"

_q = importlib.util.spec_from_file_location("qual", ROOT / "scripts/qualitative_examples.py")
qual = importlib.util.module_from_spec(_q); _q.loader.exec_module(qual)

# Trainable-parameter counts, as printed in the paper (architecture constants).
PARAMS = {"head": "4.46M", "proto": "4.53M", "adapt": "19.8M", "both": "19.9M"}


# --------------------------------------------------------------- loading
def procl(ds, learning, inp, seed=None):
    p = PROCL / f"procl__{ds}__{learning}__{inp}__seed{seed or SEED}.json"
    return json.loads(p.read_text()) if p.exists() else None


def gen(tag, seed=None):
    p = GEN / f"{tag}__seed{seed or SEED}/all_phase_test_results.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    ph = d.get("final_full") or list(d.values())[-1]
    out = {}
    for k, v in ph.items():
        for name in ("accuracy", "weighted-f1", "macro-f1"):
            if k.endswith(name):
                out[name] = v * 100 if v <= 1.5 else v
    return out or None


def m(payload, key):
    """Percentage metric from a ProCL payload."""
    if payload is None:
        return None
    return payload["metrics"][key] * 100


def mcnemar(pa, pb, ref):
    """Exact two-sided McNemar on two prediction lists against the same references."""
    b = sum(1 for x, y, r in zip(pa, pb, ref) if x == r and y != r)
    c = sum(1 for x, y, r in zip(pa, pb, ref) if x != r and y == r)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def wf1_of(preds, refs, labels):
    """Weighted F1 from raw index lists, so deltas match the reported metric."""
    from collections import Counter
    sup = Counter(refs)
    tot = 0.0
    for li in range(len(labels)):
        tp = sum(1 for p, r in zip(preds, refs) if p == li and r == li)
        fp = sum(1 for p, r in zip(preds, refs) if p == li and r != li)
        fn = sum(1 for p, r in zip(preds, refs) if p != li and r == li)
        f1 = 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
        tot += f1 * sup.get(li, 0)
    return 100.0 * tot / max(len(refs), 1)


# --------------------------------------------------------------- tables
def table1():
    """Generative ERC results. Published rows are constants from the paper."""
    pub = [
        ("MSE-Adapter [38]", "ChatGLM3-6B, 2.63M adapter", None, None, 66.23, 65.13),
        ("CoG-BART [18]", "BART-large", 66.71, 66.18, 65.95, 64.81),
        ("InstructERC [16]", "LLaMA2-13B, LoRA", None, 71.39, None, 69.15),
        ("BiosERC [36]", "LLaMA2-13B, LoRA", None, 71.19, None, 69.83),
        ("PRC-Emo [19], reported", "Qwen2.5-7B / Qwen3-8B", 71.03, 71.95, 71.50, 70.44),
    ]
    ours = []
    for label, variant in (("Ours (generative), text only", "text"),
                           ("Ours (generative), audio descriptors", "aud"),
                           ("Ours (generative), visual descriptors", "vis"),
                           ("Ours (generative), A/V descriptors", "aud_vis")):
        i = gen(f"gen__iemocap__{variant}")
        d = gen(f"gen__meld__{variant}")
        ours.append((label, "Qwen2.5-7B / Qwen3-8B",
                     i and i["accuracy"], i and i["weighted-f1"],
                     d and d["accuracy"], d and d["weighted-f1"]))
    ce = gen("gen__meld__text")
    fo = gen("t3__gen__meld__focal")
    ours.append(("Matched Qwen3 baseline", "Cross entropy", None, None,
                 ce and ce["accuracy"], ce and ce["weighted-f1"]))
    ours.append(("Matched Qwen3 diagnostic", "Focal loss", None, None,
                 fo and fo["accuracy"], fo and fo["weighted-f1"]))
    return {"published": pub, "ours": ours}


def table2():
    """ProCL versus discriminative ERC systems."""
    pub = [("DAG-ERC [34]", "Full", 67.53, 68.03, 63.98, 63.63),
           ("EmoBERTa [14]", "Full", None, 68.57, None, 65.61),
           ("SACL-LSTM [8]", "Full", None, 69.22, None, 66.45),
           ("CBERL [24]", "Full", 69.36, 69.27, 67.78, 66.89),
           ("SPCL-CL-ERC [35]", "Full", None, 69.74, None, 67.25)]
    rows = []
    spec = [("ProCL: target, frozen", "frozen_head", "target", "head"),
            ("ProCL: context, frozen", "frozen_head", "ctx", "head"),
            ("ProCL: context + V, frozen", "frozen_head", "ctx_vis", "head"),
            ("ProCL: context + A, frozen", "frozen_head", "ctx_aud", "head"),
            ("ProCL: context + A/V, frozen", "frozen_head", "ctx_aud_vis", "head"),
            ("ProCL: context + A, adapted + prototypes", "adapted_proto", "ctx_aud", "both"),
            ("ProCL: context + A/V, adapted + prototypes", "adapted_proto", "ctx_aud_vis", "both")]
    for label, learn, inp, pk in spec:
        i, d = procl("iemocap", learn, inp), procl("meld", learn, inp)
        rows.append((label, PARAMS[pk], m(i, "accuracy"), m(i, "weighted_f1"),
                     m(d, "accuracy"), m(d, "weighted_f1")))
    # our own reproductions of two of the published systems, on this split
    repro = []
    for key, name in (("spcl", "SPCL-CL-ERC"), ("emoberta", "EmoBERTa")):
        row = {"name": name}
        for ds in ("iemocap", "meld"):
            f = ROOT / f"baselines/{key}/results/{key}__{ds}__seed{SEED}.json"
            row[ds] = (100 * json.loads(f.read_text())["metrics"]["weighted_f1"]
                       if f.exists() else None)
        repro.append(row)
    return {"published": pub, "ours": rows, "reproduced": repro}


def table3():
    """Published multimodal and text ERC systems beside our pipelines."""
    pub = [("MMGCN [10]", "T+A+V graph, continuous features", 66.22, 58.65),
           ("MultiDAG+CL [25]", "T+A+V directed acyclic graph, curriculum", 69.08, 64.00),
           ("DER-GCN [1]", "T+A+V graph with event relations", 69.40, 66.10),
           ("GraphSmile [17]", "T+A+V graph, continuous features", 72.81, 66.71),
           ("BERT-ERC [30], best / student", "Text only, past and future utterances",
            "71.70 / 70.84", "67.11 / 66.65")]
    ours = []
    for label, learn, inp in (("ProCL (ours)", "adapted_proto", "ctx_aud"),
                              ("ProCL (ours)", "adapted_proto", "ctx_aud_vis")):
        i, d = procl("iemocap", learn, inp), procl("meld", learn, inp)
        setting = ("Context + audio, adapted + prototypes" if inp == "ctx_aud"
                   else "Context + A/V, adapted + prototypes")
        ours.append((label, setting, m(i, "weighted_f1"), m(d, "weighted_f1")))
    for label, variant, setting in (
            ("Generative (ours)", "aud", "PRC-Emo pipeline + audio descriptors"),
            ("Generative (ours)", "aud_vis", "PRC-Emo pipeline + A/V descriptors")):
        i, d = gen(f"gen__iemocap__{variant}"), gen(f"gen__meld__{variant}")
        ours.append((label, setting, i and i["weighted-f1"], d and d["weighted-f1"]))
    return {"published": pub, "ours": ours}


def table4():
    """Input-swap control (C2): W-F1 with context + audio + visual cues."""
    out = []
    for ds in ("iemocap", "meld"):
        for inp, tag, gtag in (("Reduced (context + cues)", "reduced",
                                f"c2__gen__{ds}__reduced"),
                               ("Full PRC-Emo prompt", "full", f"gen__{ds}__aud_vis")):
            p = PROCL / f"c2__procl__{ds}__{tag}__seed{SEED}.json"
            if not p.exists():
                sys.exit(f"table 4: missing {p}")
            pv = json.loads(p.read_text())["metrics"]["weighted_f1"] * 100
            g = gen(gtag)
            out.append((ds, inp, pv, g and g["weighted-f1"]))
    return out


def table5():
    """Two-axis ablation: learning components, then input composition."""
    block_a = [("ProCL head only", "frozen_head", "ctx_aud_vis", "head"),
               ("ProCL + prototypes", "frozen_proto", "ctx_aud_vis", "proto"),
               ("ProCL + adaptation", "adapted", "ctx_aud_vis", "adapt"),
               ("ProCL + adaptation + prototypes", "adapted_proto", "ctx_aud_vis", "both")]
    block_b = [("Target only", "adapted_proto", "target", "both"),
               ("Context", "adapted_proto", "ctx", "both"),
               ("Context + visual", "adapted_proto", "ctx_vis", "both"),
               ("Context + audio", "adapted_proto", "ctx_aud", "both"),
               ("Context + audio + visual", "adapted_proto", "ctx_aud_vis", "both")]
    def rows(spec):
        out = []
        for label, learn, inp, pk in spec:
            i, d = procl("iemocap", learn, inp), procl("meld", learn, inp)
            out.append((label, PARAMS[pk], m(i, "accuracy"), m(i, "weighted_f1"),
                        m(d, "accuracy"), m(d, "weighted_f1")))
        return out
    return {"a": rows(block_a), "b": rows(block_b)}


def table6():
    """McNemar tests of the Table 5 deltas, on this seed."""
    comparisons = [
        ("Adaptation vs. head only", ("adapted", "ctx_aud_vis"), ("frozen_head", "ctx_aud_vis")),
        ("Prototypes vs. head only", ("frozen_proto", "ctx_aud_vis"), ("frozen_head", "ctx_aud_vis")),
        ("Adaptation + prototypes vs. head only", ("adapted_proto", "ctx_aud_vis"),
         ("frozen_head", "ctx_aud_vis")),
        ("Context vs. target only", ("adapted_proto", "ctx"), ("adapted_proto", "target")),
        ("Context + audio vs. context", ("adapted_proto", "ctx_aud"), ("adapted_proto", "ctx")),
        ("Context + visual vs. context", ("adapted_proto", "ctx_vis"), ("adapted_proto", "ctx")),
        ("Context + audio vs. context + A/V", ("adapted_proto", "ctx_aud"),
         ("adapted_proto", "ctx_aud_vis")),
    ]
    out = []
    for label, a, b in comparisons:
        row = {"comparison": label}
        for ds in ("iemocap", "meld"):
            pa, pb = procl(ds, *a), procl(ds, *b)
            if pa is None or pb is None:
                row[ds] = None
                continue
            if pa["references"] != pb["references"]:
                sys.exit(f"{ds} {label}: references differ between the two runs")
            labels = pa["labels"]
            d = (wf1_of(pa["predictions"], pa["references"], labels)
                 - wf1_of(pb["predictions"], pb["references"], labels))
            p = mcnemar(pa["predictions"], pb["predictions"], pa["references"])
            row[ds] = {"delta": d, "p": p, "sig": p < 0.05}
        out.append(row)
    return out


def table7():
    """Component ablation on IEMOCAP, context + audio + visual."""
    ref = procl("iemocap", "adapted_proto", "ctx_aud_vis")
    rows = [("Full ProCL", "-", ref)]
    spec = [("- supervised contrastive loss", "lambda1 = 0", "no_supcon"),
            ("- class-balanced memory bank", "in-batch SupCon only", "no_membank"),
            ("- prototype contrastive loss", "lambda2 = 0", "no_proto_loss"),
            ("- fusion (classifier only)", "alpha = 1", "mlp_only"),
            ("- fusion (prototypes only)", "alpha = 0", "proto_only")]
    for label, change, tag in spec:
        p = PROCL / f"r3__ablate__iemocap__{tag}__seed{SEED}.json"
        rows.append((label, change, json.loads(p.read_text()) if p.exists() else None))
    return [(lab, ch, m(pl, "accuracy"), m(pl, "weighted_f1"), m(pl, "macro_f1"))
            for lab, ch, pl in rows]


def table8():
    """Per-class F1, precision and recall of the headline configuration."""
    out = {}
    for ds in ("iemocap", "meld"):
        p = procl(ds, "adapted_proto", "ctx_aud_vis")
        if p is None:
            continue
        out[ds] = [(lab.capitalize(), v["support"], v["f1"] * 100,
                    v["precision"] * 100, v["recall"] * 100)
                   for lab, v in p["per_class"].items()]
    return out


def table9():
    """Weighted and macro F1 of the main configurations."""
    rows = []
    for label, variant in (("Generative, text only", "text"),
                           ("Generative, audio descriptors", "aud"),
                           ("Generative, visual descriptors", "vis"),
                           ("Generative, A/V descriptors", "aud_vis")):
        i, d = gen(f"gen__iemocap__{variant}"), gen(f"gen__meld__{variant}")
        rows.append((label, i and i["weighted-f1"], i and i["macro-f1"],
                     d and d["weighted-f1"], d and d["macro-f1"]))
    for label, learn, inp in (
            ("ProCL head only (frozen), context + A/V", "frozen_head", "ctx_aud_vis"),
            ("ProCL adapted + prototypes, context + A", "adapted_proto", "ctx_aud"),
            ("ProCL adapted + prototypes, context + A/V", "adapted_proto", "ctx_aud_vis")):
        i, d = procl("iemocap", learn, inp), procl("meld", learn, inp)
        rows.append((label, m(i, "weighted_f1"), m(i, "macro_f1"),
                     m(d, "weighted_f1"), m(d, "macro_f1")))
    return rows


def table10(dialogue="1187", utts=(2, 3, 4, 7, 10)):
    """ProCL predictions on one MELD dialogue, one column per input composition."""
    recs = qual.load_dataset("meld")
    labels = procl("meld", "adapted_proto", "ctx_aud_vis")["labels"]
    conds = [("Context", "ctx"), ("+A", "ctx_aud"), ("+V", "ctx_vis"),
             ("+A/V", "ctx_aud_vis")]
    preds = {}
    for name, cond in conds:
        p = procl("meld", "adapted_proto", cond)
        if p is None:
            return None
        preds[name] = [labels[i] for i in p["predictions"]]
    idx = {r["utt"]: i for i, r in enumerate(recs) if str(r["conv"]) == str(dialogue)}
    if not idx:
        return None
    rows = []
    for u in (utts or sorted(idx)):
        if u not in idx:
            continue
        i = idx[u]
        r = recs[i]
        cells = {name: preds[name][i] for name, _ in conds}
        correct = [name for name, _ in conds if cells[name] == r["gold"]]
        rows.append({"utt": u, "speaker": r["speaker"], "text": r["text"],
                     "gold": r["gold"], "cells": cells, "correct": correct,
                     "audio": (r["audio"] or "").strip().lstrip("- "),
                     "visual": (r["visual"] or "").strip().lstrip("- ")})
    return {"dialogue": dialogue, "conditions": [n for n, _ in conds], "rows": rows}


def build_all():
    return {"seed": SEED, "table1": table1(), "table2": table2(), "table3": table3(),
            "table4": table4(), "table5": table5(), "table6": table6(),
            "table7": table7(), "table8": table8(), "table9": table9(),
            "table10": table10()}


if __name__ == "__main__":
    data = build_all()
    dest = ROOT / f"paper_tables/outputs/paper_tables_seed{SEED}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=1, default=str))
    print(f"wrote {dest.relative_to(ROOT) if ROOT in dest.parents else dest}")
    for k in sorted(data):
        if k.startswith("table"):
            v = data[k]
            n = (len(v) if isinstance(v, list) else
                 sum(len(x) for x in v.values() if isinstance(x, list))
                 if isinstance(v, dict) else 0)
            print(f"  {k}: {'MISSING' if v is None else str(n) + ' rows'}")
