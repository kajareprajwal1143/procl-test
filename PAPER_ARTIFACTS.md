# Paper → artifact map

What was copied into this folder, and which table or analysis each file backs.

Scope: the runs behind **Tables 3–16** of the submission's full-results appendix,
plus the **qualitative and error analysis** of §5.6–§5.7. Of those, **Tables 5, 6,
8, 9, 10, 11, 12, 13, 14, 15 and 16 reproduce exactly** from this repository
alone; the runs behind **Tables 3, 4 and 7** are here but yield different numbers
from the ones printed — see *[Three tables that do not reproduce](#three-tables-that-do-not-reproduce)*
below, and `AUDIT.md` for the full accounting. Nothing else from the campaign is
here.

`scripts/verify_paper_tables.py` re-checks all 370 appendix values against these
artifacts in one command and prints a per-table verdict; 294 reproduce.

The appendix and the main paper number their tables differently. Both numbers are
given below.

> **Seed 42 only.** Every table in the appendix is a single run on seed 42 — there
> is no mean or standard deviation anywhere in it — so this repository ships the
> seed-42 runs and nothing else. All the generators default to seed 42; a different
> `PROCL_SEEDS` writes to a tagged filename and cannot overwrite what the paper
> cites. **The one exception is Table 14**, whose selection rule is "correct on
> every one of five seeds": that artifact is kept as
> `qualitative/outputs/wins_seed42_43_44_45_46/`, and the five runs behind it are
> not shipped, so it cannot be recomputed here. The same applies to the single
> sentence in §5.6 that begins "Across five seeds".

> **IEMOCAP inputs are withheld — with a known exception.** IEMOCAP is licensed
> individually by USC SAIL and is not redistributable, so none of its *prompt or
> dataset* files are published here. Every table that reproduces at all does so
> from this repository alone, with no licensed input needed, and the §5.6–§5.7
> analyses ship as committed outputs.
> See `data/README.md`.
>
> **The exception:** six committed analysis outputs quote IEMOCAP utterance text
> verbatim, because Tables 14 and 15 are tables *of* utterances and cannot be
> shown without it — `qualitative/outputs/wins/examples.json` (628 unique
> strings), `results/summary/qualitative_examples.json` (595),
> `wins_seed42_43_44_45_46/examples.json` (231), `modality_error_analysis.json`
> (59, and its duplicate under `results/summary/`) and
> `qualitative/outputs/dialogue_tables.json` (9), plus the matching
> `EXAMPLES.md`. Earlier revisions of this file and of `data/README.md` stated
> flatly that no file carries an IEMOCAP transcript; that was wrong, and
> `AUDIT.md` records it as an open decision for the authors.

All sixteen appendix tables, mapped to the main submission and to what this
repository can show for each. Verified row by row against `PAKDD_Final.pdf`.

| Appendix | Main paper | Subject | Reproduces here? |
|---|---|---|---|
| Table 1 | — (prose) | Modifications to the inherited PRC-Emo prompt | n/a — not numeric |
| Table 2 | — (prose) | Dataset statistics | test counts only (train/valid data withheld) |
| Table 3 | Table 1 | Generative ERC results | **no** — runs present, values differ |
| Table 4 | Table 2 | ProCL versus discriminative systems | **no** — runs present, values differ |
| Table 5 | Table 3 | Published systems beside our pipelines | yes, exactly |
| Table 6 | Table 4 | Input-swap control | yes, exactly |
| Table 7 | Table 5 | Two-axis ablation over components and inputs | **no** — runs present, values differ |
| Table 8 | §5.3 text | Exact McNemar tests of the ablation comparisons | yes, exactly |
| Table 9 | Table 6 | Component ablation on IEMOCAP | yes, exactly |
| Table 10 | Table 7 | Per-class F1, precision, recall | yes, exactly |
| Table 11 | §5.4 text | Weighted and macro F1 of the main configurations | yes, exactly |
| Table 12 | Table 8 | MELD dialogue 1187 under four input compositions | yes — 6/6 utterances |
| Table 13 | §5.6 text | ProCL accuracy by cohort, vs generation and SPCL | yes, exactly |
| Table 14 | Table 9 | Five-seed wins, grouped by how the baselines fail | yes — 8/8 examples |
| Table 15 | §5.6 text | IEMOCAP dialogue Ses05M_script03_1, three systems | yes — 9/9 rows |
| Table 16 | §5.6 text | Channel wins and failures by gold label | yes, exactly |
| Fig. 2 | Fig. 2 | Representation geometry (cosine silhouette) | **no** — different runs; see `geometry.json` |

## Tables

**Table 5** — Published systems beside ours (ours: seed 42).
Our four rows only; every other row is quoted from its own paper and was not recomputed.
* ProCL, context + audio → `results/procl/procl__{iemocap,meld}__adapted_proto__ctx_aud__seed42.json`
* ProCL, context + A/V → `…__adapted_proto__ctx_aud_vis__seed42.json`
* Generative + audio → `results/generative/gen__{ds}__aud__seed42/all_phase_test_results.json`
* Generative + A/V → `results/generative/gen__{ds}__aud_vis__seed42/all_phase_test_results.json`

**Table 6** — Input-swap control (W-F1, context + audio + visual; seed 42).
* ProCL → `results/procl/c2__procl__{ds}__{full,reduced}__seed42.json`
* Generative, reduced → `results/generative/c2__gen__{ds}__reduced__seed42/`
* Generative, full → `results/generative/gen__{ds}__aud_vis__seed42/`
* Paired tests → `results/summary/c2_paired.{txt,json}`, from `scripts/paired_tests.py`

**Table 8** — Exact McNemar tests of the ablation comparisons (seed 42).
Reads the pairs of runs named in each row and tests their paired per-utterance predictions.
* Learning axis → `results/procl/procl__{ds}__{frozen_head,frozen_proto,adapted,adapted_proto}__ctx_aud_vis__seed42.json`
* Input axis → `results/procl/procl__{ds}__adapted_proto__{target,ctx,ctx_vis,ctx_aud,ctx_aud_vis}__seed42.json`
* Output → `results/summary/summary.json`, keys `<dataset>|test|<comparison>`

**Table 9** — Component ablation on IEMOCAP (seed 42).
* Variants → `results/procl/r3__ablate__iemocap__{no_supcon,no_membank,no_proto_loss,mlp_only,proto_only}__seed42.json`
* Full-model reference → `results/procl/procl__iemocap__adapted_proto__ctx_aud_vis__seed42.json`
* Validation-split counterparts are the matching `__valid.json` files.

**Table 10** — Per-class F1, precision, recall (seed 42).
* `per_class` in `results/procl/procl__iemocap__adapted_proto__ctx_aud_vis__seed42.json`

**Table 11** — Weighted and macro F1 of the main configurations (seed 42).
* Generative rows → `results/generative/gen__{ds}__{text,aud,vis,aud_vis}__seed42/all_phase_test_results.json`
* ProCL rows → `results/procl/procl__{ds}__{frozen_head__ctx_aud_vis,adapted_proto__ctx_aud,adapted_proto__ctx_aud_vis}__seed42.json`

## Qualitative and error analysis (§5.6 of the final paper)

| Claim in §5.6 | Artifact |
|---|---|
| Channel wins/failures — IEMOCAP audio 116/83, visual 114/83, A/V 120/81; MELD 159/189, 165/185, 210/210 | `error_analysis/outputs/modality_error_analysis.{txt,json}` |
| Intensity-pair resolution rates, frustrated gains, neutral→joy/surprise counts | `error_analysis/outputs/error_categories.{txt,json}` |
| Channel disturbance view | `error_analysis/outputs/modality_disturbance.{txt,json}` |
| **Table 8** (final) MELD dialogue 1187 under four input compositions | `results/summary/qualitative_examples.json`, `paper_tables/outputs/` |
| Cohort comparison — ProCL leads generation +0.80 overall, +4.62 on confusable pairs; SPCL +3.65 / +5.43 | `qualitative/outputs/cohort_baselines.{txt,json}` |
| **Table 9** (final) Examples where ProCL is right and a baseline wrong, by failure type | `qualitative/outputs/wins/examples.json`, `wins/EXAMPLES.md` |
| One IEMOCAP dialogue, ProCL vs the two baselines | `qualitative/outputs/dialogue_tables*.json` |

### The examples in full

Both example sets ship complete rather than truncated, and the cut is adjustable:

| Artifact | Contents | Knob |
|---|---|---|
| `qualitative/outputs/wins/examples.json`, `EXAMPLES.md` | **1,075** cases (495 IEMOCAP + 580 MELD) where ProCL is correct on seed 42 and the comparator wrong, each with the gold label, every comparator's prediction, the audio and visual cue text, the matched cohorts and the rule that explains it | `PROCL_WINS_TARGET` (default `0` = every candidate) |
| `qualitative/outputs/wins_seed42_43_44_45_46/` | the **281** cases (131 IEMOCAP + 150 MELD) that survive the paper's stricter rule — correct on *all five* seeds, comparator wrong on all five. This is the set Table 14 draws on. Kept as published; the other four seeds are not in this repository, so it cannot be recomputed here | — |
| `results/summary/qualitative_examples.json` | **127** dialogues printed utterance by utterance under all four input compositions — 10 IEMOCAP, all 117 MELD dialogues that contain both a modality win and a modality loss | `PROCL_EXAMPLE_DIALOGUES` (default `10,0`: ten IEMOCAP, all MELD) |

IEMOCAP is capped at ten dialogues on purpose: uncapping it reproduces 1,454 of
its 1,623 test utterances, which its licence does not allow. MELD is CC BY 4.0, so
it ships whole. With your own IEMOCAP copy in place, `PROCL_EXAMPLE_DIALOGUES=0,0`
prints every qualifying dialogue of both.

## Beyond the tables

| | |
|---|---|
| `scripts/check_retrieval_leakage.py`, `…_by_length.py` | direct check that no validation or test utterance, and no near-duplicate, can be retrieved into a prompt |
| `jobs.json`, `scripts/build_jobs.py`, `scripts/run_queue.py` | the campaign: the 46 seed-42 runs with each one's exact argv, how the matrix is built and how it was executed. `build_jobs.py --seeds 42 43 44 45 46` regenerates the full matrix |
| `scripts/figure3_geometry.py` | recomputes the silhouette geometry behind Figure 3 from the saved checkpoints |
| `scripts/build_retrieval_library.py`, `derive_modality_variants.py`, `derive_no_mouth_au.py` | rebuild the retrieval library and the prompt variants |
| `scripts/download_models.py` | fetches the two backbones |

The cohort comparison is paired per utterance against our own reproductions of
SPCL-CL-ERC and EmoBERTa in `baselines/`. Those score **below** their published
figures by design — they exist only for the paired comparison, and the paper cites
the published numbers in its results tables.

## Reproducing these numbers

No GPU is needed: every result file carries its per-utterance predictions.

```bash
P=${PROCL_PYTHON:-python}          # needs numpy, scipy, scikit-learn

# Tables 5, 6, 8, 9, 10, 11 - all six, both datasets, from this repository alone
OMP_NUM_THREADS=1 $P scripts/aggregate_results.py   # -> results/summary/summary.{txt,json}
OMP_NUM_THREADS=1 $P paper_tables/tables_data.py    # -> paper_tables/outputs/paper_tables_seed42.json
OMP_NUM_THREADS=1 $P paper_tables/make_paper_tables_pdf.py
```

Those three cover every table in scope. `aggregate_results.py` recomputes the
exact McNemar tests of Table 8 as it goes, so Table 8 needs nothing further.

### The §5.6 analyses stop at IEMOCAP, by design

IEMOCAP transcripts are not redistributable, so the inputs that the qualitative
and error analyses key on are withheld — see `data/README.md`. These scripts
therefore print an explanation and stop rather than report zero matches:

```text
error_analysis/modality_error_analysis.py      error_analysis/error_categories.py
error_analysis/modality_disturbance.py         qualitative/qualitative_patterns.py
qualitative/cohort_baselines.py                qualitative/make_qualitative_wins.py
qualitative/dialogue_table.py                  scripts/qualitative_examples.py
```

**Their results are committed**, under `error_analysis/outputs/`,
`qualitative/outputs/` and `paper_tables/outputs/`, and the PDF generators read
those outputs rather than the withheld inputs, so these still run:

```bash
OMP_NUM_THREADS=1 $P error_analysis/make_error_analysis_pdf.py
OMP_NUM_THREADS=1 $P qualitative/make_seed42_report.py
OMP_NUM_THREADS=1 $P paper_tables/make_paper_tables_pdf.py
```

The rendered PDFs are deliberately **not** committed — they only re-render the
`.json` and `.txt` files beside them, and those are tracked. The commands above
rebuild them.

`scripts/paired_tests.py` covers both datasets and skips the one it cannot do:

```bash
OMP_NUM_THREADS=1 $P scripts/paired_tests.py --datasets meld
```

A partial run writes `results/summary/c2_paired_meld.*` and leaves the complete
committed `c2_paired.*` untouched. The same guard applies to
every generator that takes `PROCL_SEEDS`: the default, seed 42, writes the
untagged filename the paper cites, and any other seed set writes a tagged one.

### What was verified

`scripts/verify_paper_tables.py` recomputes every value our side of the appendix
prints, from the committed artifacts only, and compares it with the printed
number. No GPU, no withheld data:

```bash
OMP_NUM_THREADS=1 $P scripts/verify_paper_tables.py
```

**370 checks; 294 reproduce** (265 to the printed precision, 29 within one
rounding step) **and 76 do not.** All 28 ProCL runs are self-certifying:
accuracy, weighted F1 and macro F1 recompute from their own `predictions` and
`references` arrays to the stored value for all 28.

Reproducing exactly: Tables 5, 6, 8, 9, 10, 11, 13 and 16 in full — including
Table 9's ProCL row at 70.36 / 70.14 / 69.10, Table 8's IEMOCAP deltas (+0.24,
−1.39, +2.51, +13.21, +2.41, +2.48, −0.19) with their MELD counterparts, Table
13's cohort figures (IEMOCAP n=1617, 70.3, ΔGen +0.80, ΔSPCL +3.65; confusable
pairs n=1233, +4.62, +5.43) with every significance marker, Table 16's per-class
channel effects (Frustrated +29 / +53 / +20, Excited +16 / −2 / +13), §5.7's
channel counts (116/83, 114/83, 120/81 on IEMOCAP; 159/189, 165/185, 210/210 on
MELD), its sign-test p-values, its fusion repair/harm counts (29/29 and 101/96)
and its dominant corruptions (excited→happy 13, frustrated→angry 10,
neutral→frustrated 19, sad→frustrated 14; MELD neutral→joy 41, neutral→surprise
24, 33 and 19). Also §5.3's articulation-AU figures (ProCL 70.14 → 68.94,
generation 69.57 → 70.20), and Tables 12, 14 and 15 utterance by utterance.

### Three tables that do not reproduce

The runs that Tables 3, 4 and 7 name are all committed and all load — they just
yield different numbers. The cause is in the paper, not here: **it carries two
number sets for the same runs.**

| Configuration | Tables 4 / 7 | Tables 5 / 11 | This repo |
|---|---|---|---|
| adapted+proto, context + A — IEMOCAP W-F1 | 70.85 | 69.94 | **69.94** |
| adapted+proto, context + A — MELD W-F1 | 65.87 | 63.99 | **63.99** |
| adapted+proto, context + A/V — IEMOCAP W-F1 | 70.57 | 70.14 | **70.14** |
| head only (frozen), context + A/V — IEMOCAP W-F1 | 66.73 | 67.63 | **67.63** |

Table 8 makes it explicit. Its deltas are described as "ΔW-F1 of the seed-42
runs" for the comparisons of Table 7, but they cannot be derived from Table 7's
own columns — and they match this repository exactly. On Table 7's arithmetic
prototypes alone *help* by 0.77 W-F1; on Table 8's they *hurt* by 1.39, and
significantly. §5.3's prose follows Table 7, so the paper states both versions a
paragraph apart.

Table 3 is a third set again: its focal-loss row (69.96 / 68.99) is exactly what
`gen__meld__aud_vis__seed42` scores, while the real focal run
`t3__gen__meld__focal__seed42` scores 69.46 / 68.48.

**Where those numbers come from.** Tables 3, 4 and 7 reproduce the values of an
earlier submission of this work, carried into the appendix unchanged, while
Tables 5, 8, 9, 10, 11, 13 and 16 were regenerated from the current campaign.
The earlier round's results document listed each submitted value beside a fresh
five-seed re-run; its submitted column matches this appendix exactly — 27/27 of
Table 7's values, 8/8 of Table 3's, and 6/6 of Table 4's traceable rows. A
different seed was ruled out directly: across seeds 42–46, no seed reproduces
any row of those three tables, and the closest seed changes from row to row. The
runs behind them are therefore not part of this campaign, which is why no
artifact here can agree with them.

That earlier round had also already revised the headline row these tables feed:
over five seeds, ProCL context + audio falls to 69.61 ± 1.33 W-F1 — below
SPCL-CL-ERC's 69.74 — while context + audio + visual holds at 70.13 ± 0.74. §5.1
and the conclusion state a +1.11 margin for context + audio over SPCL-CL-ERC;
seed 42 here gives +0.20 and the five-seed mean gives −0.13.

Rebuilt on context + A/V, the claim becomes 70.36 accuracy / 70.14 W-F1, **+0.40**
over SPCL-CL-ERC and +1.00 over CBERL, with the PRC-Emo shortfall at 0.67
accuracy / 1.81 W-F1 and the MELD shortfalls at 5.86 (PRC-Emo) and 2.67
(SPCL-CL-ERC). Those eight values all reproduce here, and the +0.40 at seed 42
agrees with +0.39 at the five-seed mean, so the smaller margin is the one that
survives repetition. `AUDIT.md` carries the replacement sentences, including the
one MELD claim that inverts and so needs rewording rather than renumbering;
`scripts/verify_paper_tables.py` checks them as section `S5.1-fix`.

Figure 2's silhouettes come from separate single-seed runs, as
`results/summary/geometry.json` and `scripts/figure3_geometry.py` already record;
the direction and the qualitative claim hold in both.

Full accounting, with every differing value: `AUDIT.md` and
`audit/outputs/consistency_report.pdf`.

## A caution before copying numbers across

**Table 9, `− supervised contrastive loss`.** At seed 42 removing the supervised
contrastive loss *improves* W-F1 to 72.20. Over the five seeds of the wider
campaign the value is 69.20 ± 2.26, the widest spread of any row in the study, so
seed 42 alone is **not** evidence that the loss is unnecessary. Those five-seed
figures are not in this repository, which ships the seed-42 runs the paper
reports; they are recorded here so the number is not read as more than it is.

## A note on paths

Absolute paths from the machines these experiments ran on have been replaced by
two placeholders: `<HPC_ROOT>` for the training cluster and `<REPO_ROOT>` for this
repository. They appear in the `config.model_path` field of each
`results/procl/*.json`, in the dataset and model-path defaults under `src/` and
`scripts/`, and in the generated transcripts under `*/outputs/`. Nothing reads
those fields — they are provenance metadata — so substituting your own prefix and
keeping the relative tail is enough.
