# Error analysis

Everything for the error analysis of ProCL: the rule-based error categories, the
per-channel modality analysis, and the study of where adding audio or
facial cues *disturbs* a prediction that context alone got right. Generators and
their outputs live together here.

Python: any interpreter with numpy, scipy and scikit-learn. Run every script
with `-I` and from the repository root, not from inside this folder —
each resolves its own `ROOT`, and `-I` stops the interpreter importing anything
out of the working directory.

## What is here

| File | What it does |
|---|---|
| `modality_disturbance.py` | **The disturbance study.** For each channel addition (ctx→ctx+A, ctx+V, ctx+A/V): per-seed win/loss/net counts with a paired t-test, the rows broken on *every* seed, what is in the descriptor on those rows measured against its own corpus base rate, and whether fusing both channels repairs or compounds single-channel damage. |
| `error_categories.py` | Tags each error of the headline configuration with overlapping rule-based categories (withheld facial evidence, misleading audio, context copying across a shift, valence flip, …), each with a strict counterfactual variant. |
| `modality_error_analysis.py` | Seed-42 per-channel analysis behind the paper's §5.5: wins and failures per channel, arousal direction, articulation-AU confound, prosody terms, per-class net effect. |
| `make_error_analysis_pdf.py` | Builds the error-analysis addendum PDF from `outputs/modality_error_analysis.json`. Blue marks material new relative to the submitted paper. |
| `helpers/` | Symlinks to shared modules that stay in `../scripts/` because other generators import them too. Edit `../scripts/`, not these links. |
| `outputs/` | Everything the scripts above produce. |

## Outputs

| File | Contents |
|---|---|
| `outputs/modality_disturbance.txt` / `.json` | The disturbance study on seed 42. The `.txt` is the console transcript. |
| `outputs/error_categories.txt` / `.json` | Error-category shares with their strict counterfactual variants. |
| `outputs/modality_error_analysis.txt` / `.json` | Per-channel seed-42 statistics and the worked dialogues. |
| `outputs/Qualitative_Error_Analysis.pdf` | The analysis PDF. Built on demand — rendered PDFs are not committed. |

## Regenerating

```sh
cd <repo root>
P=${PROCL_PYTHON:-python}      # an interpreter with numpy, scipy, scikit-learn
$P -I error_analysis/modality_disturbance.py                  # seed 42, the default
$P -I error_analysis/error_categories.py
$P -I error_analysis/modality_error_analysis.py               # feeds the PDF
$P -I error_analysis/make_error_analysis_pdf.py
```

`PROCL_SEEDS` selects the seed set. The default is seed 42 and writes the untagged
filenames the paper cites; any other set carries the seeds in its name, so it
cannot overwrite them. Seeds other than 42 are not shipped in this repository.

## The findings

**Seed 42 reproduces the submitted paper's §5.5 exactly** — IEMOCAP audio 116/83,
MELD audio net −30, MELD audio-visual 210/210. That is a useful check that this
pipeline computes what the paper reported.

**The paper's single-channel claim does not survive five seeds.** This is recorded
from the wider campaign, whose other four seeds are **not** in this repository, so
the table below cannot be recomputed here — it is kept because it qualifies a
claim the paper makes on seed 42 alone. On IEMOCAP only the *fused* channel has a
significant net gain:

| IEMOCAP | wins | losses | net | p |
|---|---|---|---|---|
| audio | 125.4 ± 15.6 | 108.8 ± 21.7 | +16.6 ± 26.6 | 0.24 |
| face | 89.4 ± 18.3 | 78.4 ± 12.4 | +11.0 ± 19.0 | 0.27 |
| audio+face | 123.4 ± 4.0 | 100.6 ± 15.7 | **+22.8 ± 16.6** | **0.038** |

On MELD nothing is significant (audio +1.0, face +8.4, audio+face +3.6). The
per-seed nets swing hard — IEMOCAP audio runs `[33, 36, 30, −28, 12]`, so seed 45
alone flips the sign. The honest statement is: *fusing both channels gives a
significant net gain on IEMOCAP; single channels do not, and on MELD no channel
does.*

**What actually causes the damage,** on rows where context is right on all five
seeds and context+channel wrong on all five:

* **Audio does not escalate arousal more than the text already does** — 58.3% of
  directional errors overshoot, against a 55.1% base rate for the context run's
  own errors. The control matters; without it the figure would look damning.
* **Quiet delivery is the signature.** `low energy` appears on 50% of audio-broken
  rows (+17 pts over its corpus share) and 76.9% of audio+face breakages
  (+43.9 pts). The channel misreads low-energy speech rather than over-exciting.
* **The mouth-AU confound is exonerated here.** An articulation unit (jaw drop,
  lips part, chin raiser) tops the visual block on 46–67% of broken rows against a
  **58.7% corpus base rate** — at or below chance; on MELD 0% against 42.2%. It
  does not explain the visual failures.
* **Corruptions stay inside intensity pairs** (`happy→excited`, `excited→neutral`,
  `frustrated→angry`): 77–83% of broken rows are confusable intensity pairs, the
  same cohort ProCL *wins* on. The channels help and hurt in the same place.
* **Fusion reshuffles rather than repairs.** Per seed it fixes ~36 rows where both
  single channels failed and breaks ~38 where both succeeded (net −2.4, p=0.53;
  MELD −4.2, p=0.36). Under unanimity neither direction ever holds (0 of 239, 0 of
  822), which is true but vacuous — the per-seed rate is the figure with content.

## Paths kept alive

These files moved here from `scripts/`, `qualitative/` and `results/summary/`.
Every old path is now a symlink to its new home, so earlier commands and
references still resolve:

```
scripts/error_categories.py                   -> error_analysis/error_categories.py
scripts/modality_error_analysis.py            -> error_analysis/modality_error_analysis.py
qualitative/modality_disturbance.py           -> error_analysis/modality_disturbance.py
qualitative/make_qualitative_pdf.py           -> error_analysis/make_error_analysis_pdf.py
results/summary/error_categories.json         -> error_analysis/outputs/...
results/summary/modality_error_analysis.json  -> error_analysis/outputs/...
qualitative/outputs/modality_disturbance*     -> error_analysis/outputs/...
```

`qualitative/make_qualitative_wins.py` was repointed at the new locations and
still builds. (Two paper-update generators that also read these outputs are not
distributed here.) The shared loaders (`qualitative_examples.py`,
`align_predictions.py`) stayed in `../scripts/` because the qualitative and paper
generators import them as well.
