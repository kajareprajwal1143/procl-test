# Data

Built prompt files and generated cue descriptions for both datasets. Every
experiment in the paper reads from here; **nothing in `results/` needs these
files to be re-derived**, so the paper's numbers can be checked without them.

## What this repository tracks, and what it does not

Two different reasons keep files out of git. Both are listed in `.gitignore`.

| Not tracked | Why |
|---|---|
| the MELD and IEMOCAP **train / valid** prompt variants, and all `*_Omni*.jsonl` | size: about 1.2 GB, and the analyses read only the test split |
| everything carrying **IEMOCAP transcripts** | licensing: see below |
| `Emotion_Retrieval_Library.json` (305 MB) | exceeds GitHub's 100 MB per-file limit; rebuild it with `scripts/build_retrieval_library.py` |

What *is* tracked: the two MELD test files the analysis scripts read, every
verbalised cue and interpretation file (about 6.5 MB, no transcripts), and this
README.

## Source dialogues

| File | Contents |
|---|---|
| `{meld,iemocap}.{train,valid,test}.json` | Per-dialogue sentences, emotion label indices, speaker genders |

## Built prompts

One JSONL record per utterance, as a chat triple (system / user / assistant). The
system turn carries the five-turn context, the speaker description, the explicit
and implicit interpretations, the retrieved demonstrations, and — depending on
the variant — the prosody and Action Unit blocks. The assistant turn is the gold
label.

| Suffix | Adds |
|---|---|
| `…_qwen_3_14b.jsonl` | nothing: text + context only |
| `…_Aud.jsonl` | the OpenSMILE prosody block |
| `…_Vis.jsonl` | the OpenFace Action Unit block |
| `…_Aud_Vis.jsonl` | both — **this is the file ProCL trains on.** The modality blocks are then switched on and off with `--include_audio_description` / `--include_visual_description` rather than by swapping files |
| `…_Aud_Vis_NoMouthAU.jsonl` | both, with the articulation units AU10/AU25/AU26 removed (the `c3__*__nomouthau` runs) |
| `…_Omni*.jsonl` | Qwen2.5-Omni variants: raw video, image and audio inputs rather than verbalised cues |

Built by `src/reformat_data_ft_llm_combine.py`; the modality variants are derived
with `scripts/derive_modality_variants.py` and `scripts/derive_no_mouth_au.py`.

## Generated cue and interpretation files

| File pattern | Produced by |
|---|---|
| `{ds}.{split}_spdescV6_qwen_3_14b.json` | `src/llm_bio_extract_v2.py` — speaker characteristics |
| `{ds}.{split}_ImplicitEmotion_V3_qwen_3_14b.json` | `src/llm_emotion_extract_v2.py` — explicit and implicit interpretations |
| `opensmile_{train,dev,test}_features_audio_descriptions.json` | `opensmile_feat_to_text.py` — MELD prosody, verbalised |
| `iemocap_{train,valid,test}_opensmile_utterance_wise_audio_descriptions.json` | `iemocap_opensmile_feat_to_text.py` — IEMOCAP prosody |
| `iemocap_{train,valid,test}_openface_utterance_wise_visual_descriptions.json` | `iemocap_convert_aus.py` — IEMOCAP Action Units |
| `{train,dev,test}_dialogue_visual_expressions.json` | MELD Action Units |
| `{ds}.{split}_AudioVisualDescriptions_V1_qwen_2_5_omni_7b.json` | Qwen2.5-Omni free-text audio-visual descriptions |

Prosody is verbalised as six tercile-coded fields (pitch, expressiveness, energy,
stability, tone, background noise); Action Units are the `AU*_r` intensities
thresholded at 0.8 and named. These descriptor files contain **no transcripts** —
only the verbalised cues, keyed by utterance id — so they are published in full,
including the IEMOCAP ones.

## Raw audio and video

MELD's media and the IEMOCAP release are not redistributed. They are needed only
to re-extract the descriptors, not to train from the prompts here. Get MELD from
https://affective-meld.github.io/ and IEMOCAP from https://sail.usc.edu/iemocap/.

## IEMOCAP transcripts are not in this repository

IEMOCAP is licensed individually by USC SAIL, which does not permit
redistribution, and the prompt files, source dialogues and baseline alignment
inputs all quote its transcripts verbatim. **No IEMOCAP prompt or dataset file
is published here.** Six analysis *outputs* do quote its utterance text, because
appendix Tables 14 and 15 are tables of utterances; they are listed in
`PAPER_ARTIFACTS.md` and in `AUDIT.md`, which records this as an open decision. Four things are therefore absent or redacted:

| Withheld | What it was |
|---|---|
| `data/iemocap.*` | source dialogues and every prompt variant (115 MB) |
| `baselines/spcl/upstream/IEMOCAP/` | the test rows SPCL's row-order reconstruction reads |
| `baselines/emoberta/upstream/multimodal-datasets/IEMOCAP/raw-texts/` | the per-id files EmoBERTa's id→text alignment reads |
| `full_prompt` in the ten `results/generative/*iemocap*/result_test_final_full_step-*.json` | replaced by a placeholder; the prompt quoted the target utterance, five turns of context and several retrieved training utterances |

**Every IEMOCAP number in the paper is still committed and still verifiable.**

* **Recomputes from this repository alone.** `results/procl/*.json` and
  `baselines/*/results/*.json` carry label indices, utterance ids, metrics and
  confusion matrices — no transcripts. The redacted generative dumps keep
  `metrics` and all 1,623 prediction/reference pairs, so
  `scripts/aggregate_results.py` reproduces `results/summary/summary.{txt,json}`
  **byte-for-byte**. Tables 5, 6, 8, 9, 10 and 11 of the appendix (3, 4, 6, 7 and
  the §5.3/§5.4 figures of the main paper) all come out of that, including every
  exact McNemar test.
* **Shipped as outputs, not re-derivable here.** The qualitative and error
  analyses of §5.6 key on prompt *text*, so their IEMOCAP halves cannot be
  rebuilt without the withheld files. Their results are committed under
  `qualitative/outputs/`, `error_analysis/outputs/` and `paper_tables/outputs/`.
  The scripts stop with an explicit message — see `scripts/withheld_inputs.py` —
  rather than silently reporting zero matches.

### What the analysis outputs do quote

The withheld items above are the bulk *inputs* — whole splits and whole prompt
files. The analysis outputs under `qualitative/outputs/` and
`error_analysis/outputs/` do quote individual IEMOCAP utterances, because a
qualitative analysis is unreadable without them: 131 worked examples with their
context, and ten dialogues printed in full. That is the same illustrative
quotation the paper's own example tables use, and it is a small fraction of the
corpus. The complete IEMOCAP test split is not reproduced anywhere here, and the
caps that keep it that way are documented in `PAPER_ARTIFACTS.md`.

MELD is CC BY 4.0 and wholly unaffected. Scripts that take a dataset argument can
still recompute their MELD half, for example:

```bash
python scripts/paired_tests.py --datasets meld
```

A run like that writes `results/summary/c2_paired_meld.*`, so it can never
overwrite the complete committed artifact.

### Restoring the IEMOCAP inputs with your own licensed copy

Place `iemocap.{train,valid,test}.json` here in the same per-dialogue format as
the MELD files, then run the extraction and prompt-assembly steps in the root
`README.md` to rebuild the variants — the IEMOCAP cue descriptors they need are
already present. For the baseline alignments, take `IEMOCAP/` from the upstream
SPCL-CL-ERC and `multimodal-datasets` repositories into the two paths in the
table above. The generative dumps' `full_prompt` is only an alignment key:
regenerate it by re-running the generative evaluation, or reconstruct the key
from the rebuilt prompt files.

## Attribution

MELD: S. Poria, D. Hazarika, N. Majumder, G. Naik, E. Cambria, R. Mihalcea.
*MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in
Conversations.* ACL 2019. CC BY 4.0.

IEMOCAP: C. Busso et al. *IEMOCAP: Interactive Emotional Dyadic Motion Capture
Database.* Language Resources and Evaluation, 2008. Licensed by USC SAIL.
