# Paper → repository consistency audit

Does this repository reproduce the numbers in the submission's full-results
appendix (`PAKDD_All_Results.pdf`, Tables 1–16), and does it hold anything the
appendix does not print?

Re-run the check yourself — no GPU, no withheld data:

```bash
P=${PROCL_PYTHON:-python}          # needs numpy, scipy, scikit-learn, reportlab
OMP_NUM_THREADS=1 $P scripts/verify_paper_tables.py
OMP_NUM_THREADS=1 $P scripts/verify_paper_tables.py --json audit/outputs/consistency_report.json
$P audit/make_consistency_pdf.py   # -> audit/outputs/consistency_report.pdf
```

The full write-up, with every differing value listed, is
**`audit/outputs/consistency_report.pdf`** (8 pages).

## Verdict

**370 values checked, 294 reproduce, 76 do not.** Every artifact the appendix
cites is present and loads; nothing is unverifiable. The 76 failures fall
entirely inside **appendix Tables 3, 4 and 7** (main-paper Tables 1, 2 and 5)
and **Figure 2**.

| Appendix | Main paper | Checks | Reproduce | Verdict |
|---|---|---|---|---|
| Table 2 — dataset statistics | — | 2 | 2 | test counts match |
| Table 3 — generative ERC results | Table 1 | 14 | 1 | **does not reproduce** |
| Table 4 — ProCL vs discriminative | Table 2 | 24 | 0 | **does not reproduce** |
| Table 5 — published systems | Table 3 | 8 | 8 | exact |
| Table 6 — input-swap control | Table 4 | 8 | 8 | exact |
| Table 7 — two-axis ablation | Table 5 | 36 | 1 | **does not reproduce** |
| Table 8 — McNemar deltas | §5.3 text | 14 | 14 | exact |
| Table 9 — component ablation | Table 6 | 18 | 18 | exact |
| Table 10 — per-class metrics | Table 7 | 52 | 52 | exact |
| Table 11 — weighted / macro F1 | §5.4 text | 28 | 28 | exact |
| Table 12 — MELD dialogue 1187 | Table 8 | 6 utts | 6 | exact |
| Table 13 — cohort analysis | §5.6 text | 72 | 72 | exact |
| Table 14 — five-seed wins | Table 9 | 8 examples | 8 | exact |
| Table 15 — IEMOCAP dialogue | §5.6 text | 9 rows | 9 | exact |
| Table 16 — channel gains | §5.6 text | 52 | 52 | exact |
| §5.3 articulation AUs | — | 2 | 2 | exact |
| §5.7 error analysis | — | 36 | 36 | exact |
| Fig. 2 — representation geometry | Fig. 2 | 4 | 0 | **does not reproduce** |

## Why Tables 3, 4 and 7 fail

Not a missing artifact. Every run those tables name is committed and loads — it
just yields a different number. The cause is internal to the paper: **it carries
two number sets for the same runs**, from two different campaigns.

**Where the second set comes from.** Those three tables reproduce the values of
an *earlier submission* of this work, carried into this appendix unchanged, while
Tables 5, 8, 9, 10, 11, 13 and 16 were regenerated from the current campaign. The
earlier round's own results document listed each submitted value beside a fresh
five-seed re-run of the same configuration; the submitted column of that document
matches this appendix exactly:

| Appendix table | Values identical to the earlier submission's column |
|---|---|
| Table 7 | **27 / 27** |
| Table 3 | **8 / 8** |
| Table 4 (rows traceable to that document) | **6 / 6** |

A different random seed was ruled out directly: across all five seeds of the
campaign (42–46), **no seed reproduces any row** of Tables 3, 4 or 7, and the
closest seed changes from row to row. Table 4's *frozen* rows are not in that
document either, so they come from the earlier submission's own table, which is
not in this repository.

This is why the repository cannot be made to agree with those three tables: the
runs behind them are not part of this campaign and were superseded by it.

| Configuration | Tables 4 / 7 | Tables 5 / 11 | This repo |
|---|---|---|---|
| adapted+proto, context + A — IEMOCAP W-F1 | 70.85 | 69.94 | **69.94** |
| adapted+proto, context + A — MELD W-F1 | 65.87 | 63.99 | **63.99** |
| adapted+proto, context + A/V — IEMOCAP W-F1 | 70.57 | 70.14 | **70.14** |
| head only (frozen), context + A/V — IEMOCAP W-F1 | 66.73 | 67.63 | **67.63** |

Table 8 makes the split explicit. It says its deltas are "ΔW-F1 of the seed-42
runs" for the comparisons of Table 7 — but they cannot be derived from Table 7's
columns, and they match this repository exactly:

| Comparison (IEMOCAP) | From Table 7's columns | Table 8 prints | This repo | §5.3 prose |
|---|---|---|---|---|
| prototypes vs head only | 67.50 − 66.73 = **+0.77** | **−1.39** (p=0.027, sig.) | −1.39 | "prototypes … add 0.77" |
| adaptation vs head only | 67.74 − 66.73 = **+1.01** | **+0.24** (p=0.738, n.s.) | +0.24 | "LoRA … adds 1.01" |
| adapt + proto vs head only | 70.57 − 66.73 = **+3.84** | **+2.51** (p=0.021, sig.) | +2.51 | "together they add 3.84" |
| context vs target only | 68.94 − 55.67 = **+13.27** | **+13.21** | +13.21 | "Context adds 13.27" |
| context + audio vs context | 70.85 − 68.94 = **+1.91** | **+2.41** | +2.41 | "audio a further 1.91" |

The sign of a headline claim flips between them: on Table 7's arithmetic
prototypes alone **help** by 0.77; on Table 8's they **hurt** by 1.39, and
significantly. The conclusion reports "70.98 accuracy and 70.85 W-F1" where this
repository gives 69.99 / 69.94.

**The repository's set is the self-certifying one.** All 28 ProCL runs ship their
per-utterance `predictions` and `references`; accuracy, weighted F1 and macro F1
recompute from those arrays to the stored value for all 28. Tables 5, 8, 9, 10,
11, 13 and 16 sit on that same set. Tables 4 and 7 are the outliers, and Table 3
is a third set again — in which the focal-loss row (69.96 / 68.99) is *exactly*
what `gen__meld__aud_vis__seed42` scores, while the real focal run
`t3__gen__meld__focal__seed42` scores 69.46 / 68.48.

### One claim the earlier round had already revised

The earlier results document singled out the very row this appendix still uses as
its headline. Its note reads, in substance: the submitted "ProCL: adapted +
prototypes" pair (70.98 / 70.85) was the *context + audio* row; over five seeds
context + audio falls to **69.61 ± 1.33** W-F1, *below* SPCL-CL-ERC's 69.74,
while context + audio + visual holds at **70.13 ± 0.74** and clears all five
discriminative baselines. Its conclusion was to make context + A/V the headline
instead.

The current appendix keeps context + audio and its margin. That margin depends on
which set is used:

| Source for ProCL ctx+A, IEMOCAP W-F1 | Value | vs SPCL-CL-ERC 69.74 |
|---|---|---|
| as printed in Tables 4 / 7 | 70.85 | **+1.11** |
| this repository, seed 42 | 69.94 | **+0.20** |
| five-seed mean (earlier round's re-run) | 69.61 ± 1.33 | **−0.13** |

§5.1 and the conclusion both state the +1.11. Nothing in this repository supports
it, and the five-seed figure reverses its sign. Flagged here because it is a
superiority claim, not a rounding difference; the fix is the authors' to make.

**Figure 2** is already explained inside the repository:
`results/summary/geometry.json` records that the printed silhouettes "came from
separate single-seed runs … so they differ slightly". The direction and the
qualitative claim hold in both.

## In this repository, not in the appendix

Not errors — a reproduction package may ship more than it prints.

| Artifact | In the appendix? |
|---|---|
| `results/procl/*__valid.json` (6) | no — cited only as Table 9's companions |
| `qualitative/outputs/wins/examples.json` — 1,075 seed-42 wins | Table 14 prints 8, from the 281-case five-seed set |
| `results/summary/qualitative_examples.json` — 127 dialogues | Table 12 prints 1 (MELD 1187) |
| `cohort_baselines.*` EmoBERTa columns | Table 13 prints only ΔGen and ΔSPCL |
| `error_analysis/outputs/error_categories.*` | **no table carries these rates** — see below |
| `error_analysis/outputs/modality_disturbance.*` | partly — its fusion and sign-test values back §5.7 |
| `qualitative/outputs/qualitative_patterns.*` | partly — backs §5.6 prose, no table |
| 4 byte-identical duplicates under `results/summary/` | n/a |

`error_categories` compares its recomputed rates against a `paper %` column
("withheld facial evidence 45.7 vs 40", "human disagreement NOT COMPUTABLE vs
56") and reports "errors/seed 481 (submitted: 473)". Those reference figures are
not in `PAKDD_All_Results.pdf`, so that file is anchored to an earlier draft.

## Table numbering

Checked row by row against `PAKDD_Final.pdf`: **every mapping `PAPER_ARTIFACTS.md`
states is correct.** It was incomplete — 8 of 16 appendix tables — and its scope
line under-claimed what the repository backs. Both are fixed; the full map now
lives in `PAPER_ARTIFACTS.md`.

## One thing needing an author decision

`data/README.md` states, in bold, *"No file carrying an IEMOCAP transcript is
published here."* `PAPER_ARTIFACTS.md` repeated it. IEMOCAP is licensed
individually by USC SAIL and is not redistributable, so this is a licensing
commitment. **Six committed files carry IEMOCAP utterance text verbatim:**

| File | Unique IEMOCAP utterance strings |
|---|---|
| `qualitative/outputs/wins/examples.json` | 628 |
| `results/summary/qualitative_examples.json` | 595 |
| `qualitative/outputs/wins_seed42_43_44_45_46/examples.json` | 231 |
| `error_analysis/outputs/modality_error_analysis.json` | 59 |
| `results/summary/modality_error_analysis.json` (duplicate) | 59 |
| `qualitative/outputs/dialogue_tables.json` | 9 |

The same text appears in the committed `EXAMPLES.md` files, and the paper quotes
IEMOCAP lines in Tables 14 and 15. Quoting a few utterances in a paper is normal
scholarly use; shipping several hundred as data in a public repository is what the
README promises not to do.

**Left as found.** Redacting the `text` fields would break the reproduction of
Tables 14 and 15, and that trade-off belongs to the authors. The options are to
redact and accept those two tables become uncheckable, to keep them and soften
the README, or to make the repository private.
