# Paper tables, recomputed on one seed

Tables 1–10 of `the submission PDF`, same rows and same column
layout, with our numbers replaced by their seed-42 values.

```sh
cd <repo root>
P=${PROCL_PYTHON:-python}      # an interpreter with numpy, scipy, scikit-learn
$P -I paper_tables/tables_data.py            # -> outputs/paper_tables_seed42.json
$P -I paper_tables/make_paper_tables_pdf.py  # -> outputs/ProCL_Paper_Tables_Seed42.pdf
```

`PROCL_SEEDS=43` (etc.) switches seed; filenames carry the seed.

| File | Contents |
|---|---|
| `tables_data.py` | Computes every table. Published rows are constants copied from the paper and marked as such; our rows are read from `results/procl/` and `checkpoints_gen/`. |
| `make_paper_tables_pdf.py` | Renders all ten into one PDF. |
| `outputs/paper_tables_seed42.json` | The same numbers as data, for pasting into LaTeX. |
| `outputs/ProCL_Paper_Tables_Seed42.pdf` | The document (3 pages). Built on demand — rendered PDFs are not committed. |

## What differs from the paper, structurally

* **No `±`.** The paper reports mean±std over three seeds; one seed has no spread.
* **Table 6 changes shape.** The paper gives three per-seed McNemar p-values and an
  "established in every seed" verdict. On one seed that becomes a single p-value
  and a plain p<0.05 verdict — a weaker claim, labelled as such in the PDF.
* **Published rows are shaded** (DAG-ERC, EmoBERTa, SACL-LSTM, CBERL, SPCL-CL-ERC,
  MSE-Adapter, CoG-BART, InstructERC, BiosERC, PRC-Emo, MMGCN, MultiDAG+CL,
  DER-GCN, GraphSmile, BERT-ERC). They have no seed; nothing about them was
  recomputed. Table 2 additionally carries *our reproductions* of SPCL-CL-ERC and
  EmoBERTa as a footnote — clearly separated, because the shaded published figures
  remain the ones to cite.

## Validation

**Table 10 reproduces the paper exactly** — all five utterances, all four
conditions, the same "Correct" column and the same AU intensities. The paper's
Table 10 is already a seed-42 table, so this is a direct check that this pipeline
computes what the paper reported.

## Two cautions before copying numbers across

1. **Table 7, `− supervised contrastive loss`.** At seed 42 removing SupCon
   *improves* W-F1 to 72.20, i.e. +2.06 over full ProCL. The paper reports −0.18
   and the five-seed value from the wider campaign is 69.20 ± 2.26 — the widest
   spread of any row in the study. Seed 42 is a high outlier here; do not present
   it as evidence that the loss is unnecessary. (Those five-seed figures are not
   in this repository, which ships the seed-42 runs the paper reports.)
2. **Table 4.** Seed-42 ProCL beats the generative pipeline on the IEMOCAP reduced
   input by 70.45 vs 67.31 (+3.14), where the paper's three-seed figure is +1.87.
   The direction holds but the magnitude is seed-sensitive.

Single-seed tables are for showing what one run says, not for claims about
reliability. Every table in the paper is a seed-42 single run, which is why this
repository ships that seed; the wider campaign's spreads are quoted above where
they qualify a claim.
