# Paper → artifact map

What was copied into this folder, and which table or analysis each file backs.
Scope: **Tables 5, 6, 8, 9, 10 and 11** of the submission's full-results appendix,
plus the **qualitative and error analysis** of §5.6 of the submission. Nothing else
from the campaign is here.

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

> **IEMOCAP inputs are withheld.** IEMOCAP is licensed individually by USC SAIL
> and is not redistributable, so no file carrying its transcripts is published
> here. All six tables in scope still recompute from this repository alone; the
> §5.6 analyses ship as committed outputs. See `data/README.md`.

| Appendix | Main paper | Subject |
|---|---|---|
| Table 5 | Table 3 | Published systems beside our pipelines |
| Table 6 | Table 4 | Input-swap control |
| Table 8 | §5.3 text | Exact McNemar tests of the ablation comparisons |
| Table 9 | Table 6 | Component ablation on IEMOCAP |
| Table 10 | Table 7 | Per-class F1, precision, recall |
| Table 11 | §5.4 text | Weighted and macro F1 of the main configurations |
| Tables 12, 14 | Tables 8, 9 | Qualitative examples (§5.6) |
| Table 16 | §5.6 text | Channel wins and failures (§5.6) |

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

Every command above was run against this repository after the IEMOCAP material
was withheld and the generative dumps redacted. **68 of the 68 values in Tables
6, 8, 9 and 11 reproduce exactly as printed** — including Table 9's full ProCL row
at 70.36 / 70.14 / 69.10 and Table 8's IEMOCAP deltas at +0.24, -1.39, +2.51,
+13.21, +2.41, +2.48, -0.19 with their MELD counterparts. So do Table 13's cohort
figures (IEMOCAP n=1617, 70.3, ΔGen +0.80, ΔSPCL +3.65; confusable pairs n=1233,
+4.62, +5.43), Table 16's per-class channel effects (Frustrated +29 / +53 / +20,
Excited +16 / -2 / +13) and §5.6's channel counts (116/83, 114/83, 120/81 on
IEMOCAP; 159/189, 165/185, 210/210 on MELD).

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
