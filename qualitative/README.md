# Qualitative analysis

Everything for the qualitative (non-quantitative) analysis of ProCL: the cohort
analysis, the three-way comparison against the baselines, and the 50 worked
examples. Generators and their outputs live together here.

Python: any interpreter with numpy, scipy and scikit-learn. Run every script
with `-I` and from the repository root, not from inside this folder —
each script resolves its own `ROOT` and the `-I` flag keeps the interpreter from
importing anything out of the working directory.

## What is here

| File | What it does |
|---|---|
| `qualitative_patterns.py` | Cohort analysis, ProCL vs the generative PRC-Emo pipeline. Defines the cohort rules every other script imports. |
| `cohort_baselines.py` | N-way version: ProCL vs the generative pipeline vs SPCL-CL-ERC vs EmoBERTa. Adds per-seed paired t-tests and the *excess* statistic. Holds both baseline alignments, and drops any comparator whose dumps are incomplete rather than failing. |
| `make_qualitative_wins.py` | Selects the worked examples and builds the wins Markdown / JSON (and a PDF, which is not committed). `PROCL_WINS_TARGET` caps the count; the default `0` keeps every candidate. |
| `dialogue_table.py` | Table-10-style per-utterance table for one dialogue, a column per *system*. The dialogue is chosen by the data: the one with the most rows where ProCL is right on every seed while at least two baselines are wrong on every seed. |
| `make_seed42_report.py` | One PDF of everything on seed 42. Includes the main results tables verbatim from the aggregator so they cannot drift. |
| `make_qualitative_pdf.py` | The error-analysis PDF. Reads `results/summary/modality_error_analysis.json`. Rendered PDFs are not committed, so its output does not exist until it is run. |
| `helpers/` | Symlinks to shared modules that stay in `../scripts/` because the paper-PDF generators import them too. Do not edit through these links; edit `../scripts/`. |
| `outputs/` | Everything the scripts above produce. |

## Outputs

| File | Contents |
|---|---|
| `outputs/qualitative_patterns.txt` / `.json` | Two-system cohort accuracies, plus unanimous disagreements with example utterances. The `.txt` is the console transcript. |
| `outputs/cohort_baselines.txt` / `.json` | Four-system cohort table: accuracies, raw deltas, excess over the overall gap, paired t-test p-values, per-seed McNemar. |
| `outputs/wins/examples.json` | Every seed-42 example as data: our prediction, each comparator's prediction, derived reasons, cohorts, audio and visual cues, context. |
| `outputs/wins/EXAMPLES.md` | The same, readable, with the cohort table. |
| `outputs/wins_seed42_43_44_45_46/` | The stricter five-seed selection the paper's example table draws on — 281 cases, correct on all five seeds and wrong for the comparator on all five. Kept as published; the other seeds are not in this repository, so it cannot be recomputed here. |
| `outputs/dialogue_tables.json` | The per-dialogue tables as data. |
| `make_seed42_report.py`'s PDF | The seed-42 report. Built on demand; rendered PDFs are not committed. |

## Regenerating, in this order

```sh
cd <repo root>
P=${PROCL_PYTHON:-python}      # an interpreter with numpy, scipy, scikit-learn
$P -I qualitative/qualitative_patterns.py      # -> outputs/qualitative_patterns.{txt,json}
$P -I qualitative/cohort_baselines.py          # -> outputs/cohort_baselines.{txt,json}
$P -I qualitative/dialogue_table.py            # -> outputs/dialogue_tables.json
$P -I qualitative/make_qualitative_wins.py     # reads cohort_baselines.json; -> outputs/wins/
```

`make_qualitative_wins.py` reads `outputs/cohort_baselines.json`, so run
`cohort_baselines.py` first after any change to predictions or cohort rules.

## The finding

ProCL's advantage is concentrated on **confusable intensity pairs** —
happy/excited and angry/frustrated on IEMOCAP; anger/disgust, surprise/joy and
sadness/fear on MELD. Of the eight cohorts it is the one that holds most widely
against the three comparators: measured as excess over that system pair's gap
across all utterances, it is **positive in all six system-dataset pairs and
significant in five**.

| excess | generative | SPCL-CL-ERC | EmoBERTa |
|---|---|---|---|
| IEMOCAP (n=1233) | +4.07, p=0.0070 | +2.08, p=0.0247 | +1.32, p=0.2030 |
| MELD (n=1349) | +9.75, p=0.0002 | +3.22, p=0.0088 | +8.86, p=0.0047 |

The one cell that does not reach significance is EmoBERTa on IEMOCAP — positive,
and the smallest of the six margins. The MELD row carries the weight: ProCL
loses to all three comparators on MELD overall and still wins that cohort, so
the advantage cannot be an artefact of our reproductions scoring low.

The unanimous disagreements say the same thing. Among rows ProCL gets right on
every seed while a comparator is wrong on every seed, intensity pairs are
87.3% (vs SPCL) and 87.7% (vs EmoBERTa) on IEMOCAP, and 100% (vs generative) and
81.5% (vs EmoBERTa) on MELD.

Weaker claims, recorded so they are not overstated. **Sarcasm-like wording** is
positive in all six cells but significant in only two (both MELD); on IEMOCAP it
is +2.22 to +2.64 at p≥0.23. **Rare classes** reach significance against all
three comparators on MELD only — and there against EmoBERTa by +21.38 excess
(p=0.0140, McNemar p<0.05 on every seed), the largest single cohort effect
in the study. **Emotional continuation** is significant against all three on
IEMOCAP and significantly *negative* against all three on MELD, so it is a
dataset effect, not a property of the method. ProCL loses the **neutral** class
on both datasets against all three comparators.

## On the reproduced baselines

`cohort_baselines.py` uses our own reproductions of SPCL-CL-ERC
(`../baselines/spcl/`) and EmoBERTa (`../baselines/emoberta/`), aligned per
utterance. SPCL ships no utterance ids, so its test row order is reconstructed
from `build_dataset()` semantics and checked element-wise against every dump's
own references and golds. EmoBERTa shuffles per seed, so upstream was patched to
carry `uttid` through the input dict and the alignment goes id → source file →
text, behind three gates (same id set on every seed; dump references == source
labels; mapped pairs agree on gold). Both map completely: 1622/1622 on IEMOCAP
and 2610/2610 on MELD, zero gold disagreements, the single unmatched row being
our extra IEMOCAP `happy` utterance.

The spreads below come from the wider five-seed campaign, whose other seeds are
not in this repository; they are kept because they characterise the reproductions.

Both reproductions score below their published figures, SPCL because it runs
**one fixed hyperparameter configuration** where the authors grid-searched per
seed, EmoBERTa because we run its **past-only** configuration (ProCL also sees
only preceding context, whereas EmoBERTa's best MELD figure reads future
utterances):

| | reproduced | published |
|---|---|---|
| SPCL IEMOCAP W-F1 | 67.27 ± 0.59 | 69.74 |
| SPCL MELD W-F1 | 65.32 ± 0.61 | 66.35 |
| EmoBERTa IEMOCAP W-F1 | 67.99 ± 0.74 | 68.57 |
| EmoBERTa MELD W-F1 | 63.55 ± 0.77 | 64.55 (past-only), 65.61 (best) |

Use them for paired, per-utterance comparison only — that is what the alignment
buys and the gap does not invalidate. **Any results table must cite the
published figures**, never these.

## Paths kept alive

The files moved here from `results/summary/`, which is now a set of symlinks
into `outputs/`, so earlier paths still resolve. The shared helpers (`qualitative_examples.py`, `align_predictions.py`,
`error_categories.py`) stayed in `../scripts/` because the paper-table and
`modality_error_analysis.py` and `paired_tests.py`
import them.
