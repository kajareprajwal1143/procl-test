#!/usr/bin/env python3
"""Train and evaluate EmoBERTa for one (dataset, seed), dumping per-utterance predictions.

Replaces upstream's train-erc-text-full.py for two reasons:
  * it reads `hp.json` produced by an Optuna search we deliberately do not run --
    we use the authors' OWN tuned learning rate for this exact configuration,
    recorded in their repo under results/<DS>/roberta-large/final/...-seed-42/hp.json;
  * upstream targets an older transformers (`evaluation_strategy`), while this
    environment has 4.51 (`eval_strategy`).

Configuration is the authors' past-only setting: speaker_mode=upper,
num_past_utterances=1000, num_future_utterances=0, batch_size=4, roberta-large.
Past-only is chosen because ProCL also sees only preceding context, so the
per-utterance comparison is matched. The authors' published means for exactly
this configuration are IEMOCAP 68.57 and MELD 64.55 (their overall MELD best,
65.61, additionally reads future utterances, which our model never sees).

Writes results/emoberta__<ds>__seed<seed>.json with predictions, references and
the utterance id of every row, so alignment onto our split is by id.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream"
sys.path.insert(0, str(UP))

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

from utils import ErcTextDataset, get_num_classes          # noqa: E402  (needs sys.path)

# the authors' tuned learning rate for speaker_mode=upper, past=1000, future=0, bs=4
LR = {"IEMOCAP": 8.84892126498794e-06, "MELD": 9.849511087489614e-06}
PUBLISHED = {"IEMOCAP": 68.57, "MELD": 64.55}
CFG = dict(speaker_mode="upper", num_past_utterances=1000,
           num_future_utterances=0, batch_size=4, roberta="large")


def metrics(ep):
    logits, labels = ep
    pred = np.argmax(logits, axis=1)
    return {"f1_weighted": f1_score(labels, pred, average="weighted"),
            "f1_micro": f1_score(labels, pred, average="micro"),
            "f1_macro": f1_score(labels, pred, average="macro")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["IEMOCAP", "MELD"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=float, default=None,
                    help="override; default is the authors' NUM_TRAIN_EPOCHS")
    ap.add_argument("--tag", default=None, help="output filename stem")
    a = ap.parse_args()

    ds = a.dataset
    epochs = a.epochs if a.epochs is not None else 15.0
    tag = a.tag or f"emoberta__{ds.lower()}__seed{a.seed}"
    outdir = HERE / "scratch" / tag
    outdir.mkdir(parents=True, exist_ok=True)

    ckpt = f"roberta-{CFG['roberta']}"
    n_classes = get_num_classes(ds)
    common = dict(DATASET=ds, speaker_mode=CFG["speaker_mode"],
                  num_past_utterances=CFG["num_past_utterances"],
                  num_future_utterances=CFG["num_future_utterances"],
                  model_checkpoint=ckpt, ROOT_DIR=str(UP / "multimodal-datasets") + "/",
                  SEED=a.seed)
    tr = ErcTextDataset(SPLIT="train", **common)
    va = ErcTextDataset(SPLIT="val", **common)
    te = ErcTextDataset(SPLIT="test", **common)
    print(f"[{tag}] sizes  train={len(tr)}  val={len(va)}  test={len(te)}", flush=True)

    args = TrainingArguments(
        output_dir=str(outdir),
        eval_strategy="epoch", logging_strategy="epoch", save_strategy="epoch",
        save_total_limit=1,
        per_device_train_batch_size=CFG["batch_size"],
        per_device_eval_batch_size=CFG["batch_size"] * 2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_weighted", greater_is_better=True,
        seed=a.seed, fp16=torch.cuda.is_available(),
        learning_rate=LR[ds], num_train_epochs=epochs,
        weight_decay=0.01, warmup_ratio=0.2,
        report_to=[], disable_tqdm=True, logging_first_step=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=n_classes)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                      processing_class=AutoTokenizer.from_pretrained(ckpt, use_fast=True),
                      compute_metrics=metrics)
    trainer.train()
    val = trainer.evaluate()
    print(f"[{tag}] val f1_weighted = {100 * val['eval_f1_weighted']:.2f}", flush=True)

    out = trainer.predict(te)
    pred_ix = np.argmax(out.predictions, axis=1)
    id2e = te.id2emotion
    preds = [id2e[int(i)] for i in pred_ix]
    refs = [id2e[int(i)] for i in out.label_ids]
    uttids = te.uttids()
    assert len(preds) == len(refs) == len(uttids) == len(te), "length mismatch in dump"

    wf1 = f1_score(out.label_ids, pred_ix, average="weighted")
    dump = {"run_tag": tag, "system": "EmoBERTa (tae898/erc)", "task": ds.lower(),
            "seed": a.seed, "split": "test",
            "config": {**CFG, "learning_rate": LR[ds], "epochs": epochs,
                       "note": "authors' tuned LR for this configuration; no HP search re-run"},
            "published_for_this_config": PUBLISHED[ds],
            "labels": [id2e[i] for i in sorted(id2e)],
            "uttids": uttids, "predictions": preds, "references": refs,
            "metrics": {"weighted_f1": float(wf1),
                        "macro_f1": float(f1_score(out.label_ids, pred_ix, average="macro")),
                        "val_weighted_f1": float(val["eval_f1_weighted"])},
            "n": len(preds)}
    dest = HERE / "results" / f"{tag}.json"
    dest.write_text(json.dumps(dump))
    print(f"[{tag}] test W-F1 = {100 * wf1:.2f}  n={len(preds)}  -> {dest}", flush=True)


if __name__ == "__main__":
    main()
