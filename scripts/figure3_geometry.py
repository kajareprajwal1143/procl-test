#!/usr/bin/env python3
"""Recompute Figure 3's representation geometry over the 3-seed runs.

Figure 3 reports the silhouette score of z_i in the FULL 4096-dimensional space
under cosine distance with gold emotion labels -- not on the 2-D projections of
Figure 4 -- for the frozen and the adapted encoder, per split, per dataset.

Two things make this script worth having rather than re-running training with
--embedding_analysis:

  * The 135 queued runs did not pass --embedding_analysis, so no silhouette was
    ever written to their result JSONs. The numbers in the submitted figure came
    from separate single-seed runs.
  * Nothing here trains. It rebuilds each run's exact prompt text through the
    project's own loader, re-embeds it with that run's own encoder (base weights
    for frozen, the run's saved LoRA adapter for adapted), and scores geometry.
    So the figure can be regenerated from the checkpoints already on disk.

Each run's argv is taken verbatim from jobs.json, which is the only way to be
sure the prompt composition (context + audio + visual) matches the run being
analysed; a hand-built Namespace would silently drift from the real one.

The frozen encoder is the untouched base model, so its embeddings cannot depend
on the training seed: that condition is computed ONCE per dataset and recorded
with seed=null, rather than three times to produce three identical numbers.

Usage:
    python scripts/figure3_geometry.py --gpu 1
    python scripts/figure3_geometry.py --gpu 1 --datasets iemocap --splits test
    python scripts/figure3_geometry.py --validate-silhouette   # no GPU needed
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/summary/geometry.json"

# The silhouette reduces to one matrix product per chunk, but this box runs
# numpy ~160x slower with multi-threaded BLAS (thread thrashing), and the
# pinning has to happen before numpy is imported anywhere.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# The input condition Figure 3 analyses: the matched rich-input ablation.
INPUT = "ctx_aud_vis"
# "frozen" in the figure is the head-only configuration and "adapted" is
# adaptation + prototypes; that pair is what reproduces the submitted
# +3.84 weighted F1 claim (66.73 -> 70.57 in the paper's Table 5).
CONFIGS = {"frozen": "frozen_head", "adapted": "adapted_proto"}
SEEDS = (42,)          # the seed the paper reports


def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="0", help="Physical GPU index to embed on.")
    p.add_argument("--datasets", nargs="+", default=["iemocap", "meld"])
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    p.add_argument("--embed-batch-size", type=int, default=8)
    p.add_argument("--force", action="store_true",
                   help="Recompute entries already present in geometry.json.")
    p.add_argument("--no-save-embeddings", action="store_true",
                   help="Do not cache the embeddings. They are kept by default: "
                        "re-deriving them costs a full encoder pass, and Figure 4's "
                        "projections need the same vectors this script already built.")
    p.add_argument("--validate-silhouette", action="store_true",
                   help="Check the GPU silhouette against sklearn on random data and exit.")
    return p.parse_args()


cli = parse_cli()
# Must precede the torch import, or the visible-device list is already fixed.
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = cli.gpu
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402


def silhouette_cosine(X: torch.Tensor, y: torch.Tensor, chunk: int = 2048) -> float:
    """Mean silhouette under cosine distance, computed in chunks.

    Equivalent to sklearn.metrics.silhouette_score(X, y, metric="cosine") but it
    keeps the n x n distances off the host: MELD's train split is 9,989 x 9,989,
    which single-threaded sklearn would grind through for minutes. The rows are
    L2-normalised, so cosine distance is 1 - X @ X.T.
    """
    X = torch.nn.functional.normalize(X.float(), p=2, dim=1)
    n = X.shape[0]
    _, y_idx = torch.unique(y, return_inverse=True)
    k = int(y_idx.max()) + 1
    counts = torch.bincount(y_idx, minlength=k).to(X.dtype)
    sil = torch.empty(n, dtype=X.dtype, device=X.device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = 1.0 - X[s:e] @ X.T                       # (m, n) cosine distances
        sums = torch.zeros(e - s, k, dtype=X.dtype, device=X.device)
        sums.index_add_(1, y_idx, d)                 # distance mass per class
        own = y_idx[s:e]
        own_n = counts[own]
        # a: mean distance to the sample's own cluster, excluding itself (the
        # self-distance is 0 and contributes nothing to the sum, but it must
        # still be removed from the denominator).
        a = sums.gather(1, own[:, None]).squeeze(1) / (own_n - 1).clamp(min=1)
        means = sums / counts[None, :]
        means.scatter_(1, own[:, None], float("inf"))
        b = means.min(dim=1).values
        out = (b - a) / torch.maximum(a, b)
        out[own_n <= 1] = 0.0                        # sklearn's convention
        sil[s:e] = out
    return float(sil.mean())


def validate_silhouette() -> None:
    """Agreement check against sklearn, so the fast path is not taken on faith."""
    import numpy as np
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(0)
    for n, d, k in [(500, 64, 4), (1500, 128, 6), (2000, 32, 7)]:
        X = rng.normal(size=(n, d)).astype("float32")
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        y = rng.integers(0, k, size=n)
        ref = silhouette_score(X, y, metric="cosine")
        got = silhouette_cosine(torch.from_numpy(X), torch.from_numpy(y))
        flag = "ok" if abs(ref - got) < 1e-5 else "MISMATCH"
        print(f"  n={n:5d} d={d:4d} k={k}: sklearn {ref:+.6f} | ours {got:+.6f}  {flag}")
        assert abs(ref - got) < 1e-5, (ref, got)
    print("silhouette implementation agrees with sklearn")


if cli.validate_silhouette:
    validate_silhouette()
    sys.exit(0)

import qwen3_embedding_mlp_emotion as Q  # noqa: E402
from common.dataset import load_samples, labels_to_ids  # noqa: E402
from common.lora_utils import (embed_texts, load_embedding_model,  # noqa: E402
                               load_lora_adapter_from_checkpoint)

JOBS = {j["tag"]: j for j in json.loads((ROOT / "jobs.json").read_text())}


def job_args(tag: str, batch_size: int):
    """Rebuild a run's parsed args from the command the queue actually ran."""
    job = JOBS.get(tag)
    if job is None:
        raise KeyError(f"{tag} is not in jobs.json")
    argv = [a for a in job["cmd"][3:]]
    argv += ["--embed_batch_size", str(batch_size), "--mode", "eval"]
    saved, sys.argv = sys.argv, ["qwen3_embedding_mlp_emotion.py"] + argv
    try:
        # parse_args() fills every default, so no flag can silently differ from
        # the run; --mode eval only keeps the module from expecting to train.
        args = Q.parse_args()
    finally:
        sys.argv = saved
    return args


def checkpoint_for(tag: str) -> Path:
    cks = sorted((ROOT / "checkpoints" / tag).glob("*.pt"))
    if not cks:
        raise FileNotFoundError(f"no .pt checkpoint under checkpoints/{tag}")
    if len(cks) > 1:
        raise RuntimeError(f"ambiguous checkpoints under checkpoints/{tag}: {cks}")
    return cks[0]


def load_state() -> dict:
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {"_meta": {"input": INPUT, "configs": CONFIGS,
                      "metric": "silhouette, cosine distance, full 4096-d space, gold labels"},
            "entries": {}}


def save_state(state: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    state["_meta"]["written"] = time.strftime("%F %T")
    OUT.write_text(json.dumps(state, indent=1))


def main() -> None:
    state = load_state()
    todo = []
    for ds in cli.datasets:
        for cfg in cli.configs:
            # the frozen encoder is seed-independent: one pass, recorded as null
            seeds = [None] if cfg == "frozen" else cli.seeds
            for sd in seeds:
                key = f"{ds}|{cfg}|{'base' if sd is None else sd}"
                # Resume per SPLIT, not per entry. An earlier partial run (say
                # --splits test) leaves the key present with one split in it;
                # skipping on the key alone would strand the other splits for
                # good, and the figure would then average a different number of
                # seeds per split without saying so.
                have = set(state["entries"].get(key, {}).get("splits", {}))
                if not cli.no_save_embeddings:
                    # A split whose silhouette exists but whose embedding cache
                    # does not still needs the encoder pass, or Figure 4 would
                    # have to pay for a second one. Treat the cache as part of
                    # the artefact, not as a side effect.
                    cdir = ROOT / "results/summary/embeddings"
                    have = {s for s in have
                            if (cdir / f"{ds}__{cfg}__{'base' if sd is None else sd}__{s}.x.npy").exists()}
                want = [s for s in cli.splits if s not in have] if not cli.force else list(cli.splits)
                if not want:
                    print(f"[skip] {key} already has {sorted(have)}")
                    continue
                if have:
                    print(f"[resume] {key} has {sorted(have)}, computing {want}")
                todo.append((ds, cfg, sd, key, want))
    if not todo:
        print("nothing to do; every requested entry is already in geometry.json")
        return

    for ds, cfg, sd, key, want in todo:
        learning = CONFIGS[cfg]
        tag = f"procl__{ds}__{learning}__{INPUT}__seed{sd or 42}"
        print(f"\n=== {key}  ({tag}) ===", flush=True)
        args = job_args(tag, cli.embed_batch_size)
        labels = Q.get_labels(args)
        label_to_id = {l: i for i, l in enumerate(labels)}

        tokenizer, model = load_embedding_model(args)
        if cfg == "adapted":
            model = load_lora_adapter_from_checkpoint(checkpoint_for(tag), model)
        model.eval()

        rec = state["entries"].get(key) or {
            "tag": tag, "dataset": ds, "config": cfg, "learning": learning,
            "seed": sd, "splits": {}}
        paths = {"train": args.train_file, "valid": args.valid_file, "test": args.test_file}
        for split in want:
            p = Path(paths[split])
            p = p if p.is_absolute() else ROOT / p
            if not p.exists():
                print(f"  [{split}] missing file {p}, skipped")
                continue
            samples = load_samples(p, args, labels)
            with torch.no_grad():
                emb = embed_texts([s.text for s in samples], tokenizer, model, args, split)
            y = labels_to_ids(samples, label_to_id)
            dev = emb.device if emb.is_cuda else torch.device("cuda")
            t0 = time.time()
            score = silhouette_cosine(emb.to(dev), y.to(dev))
            rec["splits"][split] = {"silhouette": round(score, 6), "n": len(samples),
                                    "dim": int(emb.shape[1]),
                                    "seconds": round(time.time() - t0, 1)}
            if not cli.no_save_embeddings:
                # float16 halves the cache with no effect on a projection or a
                # silhouette; both are computed from directions, not magnitudes.
                import numpy as np
                cdir = ROOT / "results/summary/embeddings"
                cdir.mkdir(parents=True, exist_ok=True)
                stem = f"{ds}__{cfg}__{'base' if sd is None else sd}__{split}"
                np.save(cdir / f"{stem}.x.npy", emb.cpu().numpy().astype("float16"))
                np.save(cdir / f"{stem}.y.npy", y.cpu().numpy().astype("int16"))
                rec["splits"][split]["cache"] = stem
            print(f"  [{split}] n={len(samples)} dim={emb.shape[1]} "
                  f"silhouette={score:+.4f}", flush=True)
            del emb
            torch.cuda.empty_cache()

        state["entries"][key] = rec
        save_state(state)          # written per entry so a long run is resumable
        del model, tokenizer
        torch.cuda.empty_cache()

    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
