# Qualitative wins — full ProCL vs its comparators

## The pattern ProCL wins on

**IEMOCAP.** Over all 1617 comparable utterances the systems score 70.1 (ProCL) against 69.9 (generative), 67.2 (SPCL), 67.8 (EmoBERTa). Split by whether the gold label is neutral, those single numbers hide opposite behaviour: on **neutral** gold (24% of the test set) ProCL is 69.2 against 82.1 (generative), 73.0 (SPCL), 71.1 (EmoBERTa), while on **every non-neutral emotion** ProCL leads at 70.3 against 66.1 (generative), 65.4 (SPCL), 66.7 (EmoBERTa). Within the non-neutral part, confusable intensity pairs are 70.3 against 66.1, 65.4, 66.7 (n=1233), and affect-incongruent, sarcasm-like wording is 64.9 against 62.6, 61.6, 60.0 (n=85).

**MELD.** Over all 2601 comparable utterances the systems score 63.2 (ProCL) against 70.3 (generative), 64.9 (SPCL), 64.3 (EmoBERTa). Split by whether the gold label is neutral, those single numbers hide opposite behaviour: on **neutral** gold (48% of the test set) ProCL is 69.1 against 86.6 (generative), 74.2 (SPCL), 79.6 (EmoBERTa), while on **every non-neutral emotion** ProCL leads at 57.8 against 55.1 (generative), 56.3 (SPCL), 50.0 (EmoBERTa). Within the non-neutral part, confusable intensity pairs are 57.8 against 55.1, 56.3, 50.0 (n=1349), and affect-incongruent, sarcasm-like wording is 48.5 against 36.3, 42.6, 42.2 (n=54).

**The pattern, stated precisely.** ProCL's advantage is concentrated on **confusable intensity pair**. Of the 8 cohorts tested it is the one that holds most widely: measured as excess over that system pair's gap across all utterances, it is positive in all 6 system-dataset pairs and significant in 5 of 6 (IEMOCAP +4.07 vs generative, p=0.0070; +2.08 vs SPCL, p=0.0247; +1.32 vs EmoBERTa, p=0.2030. MELD +9.75 vs generative, p=0.0002; +3.22 vs SPCL, p=0.0088; +8.86 vs EmoBERTa, p=0.0047). The one pair that does not reach significance is EmoBERTa on IEMOCAP (+1.32, p=0.2030) - positive, and the smallest of the six margins; it is not established and is not leaned on. The excess control matters because our baseline reproductions are fixed-configuration: a raw cohort gap would partly just re-report the overall gap between the systems. On MELD ProCL <i>loses</i> to the comparators overall and still wins this cohort, and an advantage that runs against the overall ranking cannot be an artefact of the reproduction gap.

**What this does not show.** Some cohorts favour ProCL against part of the field only: <i>affect-incongruent (sarcasm-like)</i> wins against generative on MELD, EmoBERTa on MELD, but not against generative on IEMOCAP, SPCL on IEMOCAP, EmoBERTa on IEMOCAP, SPCL on MELD; <i>short generic turn</i> wins against generative on MELD, SPCL on MELD, EmoBERTa on MELD, but not against generative on IEMOCAP, SPCL on IEMOCAP, EmoBERTa on IEMOCAP; <i>rare class</i> wins against generative on MELD, SPCL on MELD, EmoBERTa on MELD, but not against generative on IEMOCAP, SPCL on IEMOCAP, EmoBERTa on IEMOCAP. Several of these cohorts are small, so this may be a matter of statistical power rather than absence of an effect - but as measured, they are not established, and the write-up does not lean on them.

## Method

281 utterances where ProCL (adaptation + prototypes, context + audio + visual) is correct on **all five seeds** and the comparator is wrong on **all five**.

Comparators: `generative` = the PRC-Emo generative pipeline on the full prompt; `spcl` = SPCL-CL-ERC (EMNLP 2022) reproduced on our split; `emoberta` = EmoBERTa (NAACL/arXiv 2021) reproduced on our split, past-only; `frozen` = ProCL's encoder with no adaptation and no prototypes; `mlp_only` / `proto_only` = the fusion gate forced to one branch (IEMOCAP only). GraphSmile and DER-GCN release no per-utterance predictions, so they cannot be compared this way.

Both external baselines are reproductions. SPCL runs one fixed hyperparameter configuration where the authors grid-searched per seed, so it scores below their published figure (IEMOCAP 67.3 vs 69.7, MELD 65.3 vs 66.4). EmoBERTa uses the authors' own tuned learning rate for the configuration we run, so it should land close to its published 68.57 / 64.55. Neither gap affects paired per-utterance comparison, which is all they are used for here. **Cite the published numbers in any results table, not these.**

Reasons are derived from the record by the rules in `derive_reasons()` (rule id shown), not written by hand.

## Cohort accuracies, ProCL and 3 comparators

Mean over 5 seeds. *excess* is the cohort gap minus that system pair's gap over all utterances; p is a paired t-test over seeds (df=4). Produced by `qualitative/cohort_baselines.py`.

### IEMOCAP

All 1617 comparable utterances: ProCL 70.1, generative 69.9, SPCL 67.2, EmoBERTa 67.8.

| cohort | n | ProCL | generative | SPCL | EmoBERTa | excess vs generative | p | excess vs SPCL | p | excess vs EmoBERTa | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affect-incongruent (sarcasm-like) | 85 | 64.9 | 62.6 | 61.6 | 60.0 | +2.22 | 0.2980 | +0.42 | 0.6049 | +2.64 | 0.2268 |
| emotional shift | 681 | 60.7 | 64.0 | 61.4 | 63.5 | -3.43 | **0.0005** | -3.52 | **0.0018** | -5.03 | **0.0000** |
| emotional continuation | 905 | 77.0 | 74.3 | 71.6 | 71.2 | +2.54 | **0.0004** | +2.57 | **0.0019** | +3.51 | **0.0000** |
| short generic turn | 330 | 71.5 | 71.7 | 67.2 | 68.6 | -0.32 | 0.7741 | +1.43 | 0.1359 | +0.61 | 0.5304 |
| long turn | 203 | 73.0 | 74.2 | 67.7 | 69.1 | -1.32 | 0.1127 | +2.45 | **0.0244** | +1.64 | 0.1424 |
| confusable intensity pair | 1233 | 70.3 | 66.1 | 65.4 | 66.7 | +4.07 | **0.0070** | +2.08 | **0.0247** | +1.32 | 0.2030 |
| rare class | 142 | 58.7 | 61.4 | 48.2 | 54.1 | -2.81 | 0.3374 | +7.69 | 0.1112 | +2.35 | 0.6402 |
| neutral gold | 384 | 69.2 | 82.1 | 73.0 | 71.1 | -13.05 | **0.0070** | -6.67 | **0.0247** | -4.23 | 0.2030 |

### MELD

All 2601 comparable utterances: ProCL 63.2, generative 70.3, SPCL 64.9, EmoBERTa 64.3.

| cohort | n | ProCL | generative | SPCL | EmoBERTa | excess vs generative | p | excess vs SPCL | p | excess vs EmoBERTa | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affect-incongruent (sarcasm-like) | 54 | 48.5 | 36.3 | 42.6 | 42.2 | +19.26 | **0.0033** | +7.59 | 0.0641 | +7.33 | **0.0044** |
| emotional shift | 1348 | 58.3 | 63.5 | 58.7 | 57.7 | +1.75 | **0.0017** | +1.25 | **0.0148** | +1.55 | 0.0524 |
| emotional continuation | 973 | 68.9 | 78.6 | 72.7 | 73.1 | -2.67 | **0.0017** | -2.10 | **0.0075** | -3.12 | **0.0123** |
| short generic turn | 715 | 71.6 | 75.9 | 71.5 | 70.8 | +2.70 | **0.0051** | +1.74 | **0.0404** | +1.84 | **0.0127** |
| long turn | 38 | 42.1 | 57.9 | 55.3 | 49.5 | -8.75 | **0.0204** | -11.50 | 0.0541 | -6.34 | 0.3022 |
| confusable intensity pair | 1349 | 57.8 | 55.1 | 56.3 | 50.0 | +9.75 | **0.0002** | +3.22 | **0.0088** | +8.86 | **0.0047** |
| rare class | 116 | 39.1 | 31.6 | 30.5 | 18.8 | +14.62 | **0.0223** | +10.28 | **0.0497** | +21.38 | **0.0140** |
| neutral gold | 1252 | 69.1 | 86.6 | 74.2 | 79.6 | -10.50 | **0.0002** | -3.47 | **0.0088** | -9.54 | **0.0047** |

## Error analysis: where adding audio or video disturbs the prediction

Relative to the context-only run, a *win* is an utterance the channel fixes and a *loss* is one it breaks. All counts are over 5 seeds; the *5/5* columns require context right on all five seeds and context+channel wrong on all five. Produced by `error_analysis/modality_disturbance.py`.

### IEMOCAP (n=1623)

| channel added | wins | losses | net | t-test p | broken 5/5 | fixed 5/5 |
|---|---|---|---|---|---|---|
| audio | 125.4 | 108.8 | +16.6 | 0.2357 | 12 | 18 |
| face | 89.4 | 78.4 | +11.0 | 0.2654 | 3 | 3 |
| audio+face | 123.4 | 100.6 | +22.8 | **0.0376** | 13 | 19 |

- **audio** — arousal too high on 7 broken rows (58% of directional ones) vs 55% for the context run's own errors.
- **audio** — over-represented prosody: *low energy* (+17 pts), *noticeable background noise* (+16 pts), *slightly rough tone* (+9 pts).
- **face** — arousal too high on 1 broken rows (33% of directional ones) vs 55% for the context run's own errors.
- **face** — top facial unit is speech articulation on 67% of broken rows vs 59% corpus base rate.
- **audio+face** — arousal too high on 6 broken rows (46% of directional ones) vs 55% for the context run's own errors.
- **audio+face** — top facial unit is speech articulation on 46% of broken rows vs 59% corpus base rate.
- **audio+face** — over-represented prosody: *low energy* (+44 pts), *minimal background noise* (+36 pts), *low-pitched* (+21 pts).

**Fusion.** Per seed, fusion repairs 36 rows and breaks 38, net -2.4 (p=0.5307). Under unanimity neither direction holds, so fusion reshuffles rather than rescues.

### MELD (n=2610)

| channel added | wins | losses | net | t-test p | broken 5/5 | fixed 5/5 |
|---|---|---|---|---|---|---|
| audio | 171.8 | 170.8 | +1.0 | 0.9597 | 4 | 5 |
| face | 184.6 | 176.2 | +8.4 | 0.7539 | 3 | 8 |
| audio+face | 185.2 | 181.6 | +3.6 | 0.8611 | 5 | 5 |

- **audio** — arousal too high on 3 broken rows (75% of directional ones) vs 63% for the context run's own errors.
- **face** — arousal too high on 2 broken rows (100% of directional ones) vs 63% for the context run's own errors.
- **face** — top facial unit is speech articulation on 0% of broken rows vs 42% corpus base rate.
- **audio+face** — arousal too high on 2 broken rows (50% of directional ones) vs 63% for the context run's own errors.
- **audio+face** — top facial unit is speech articulation on 20% of broken rows vs 42% corpus base rate.
- **audio+face** — over-represented prosody: *stable speech* (+68 pts), *stable voice* (+27 pts), *clear tone* (+27 pts).

**Fusion.** Per seed, fusion repairs 64 rows and breaks 68, net -4.2 (p=0.3601). Under unanimity neither direction holds, so fusion reshuffles rather than rescues.

## Per-utterance predictions on one dialogue

In the shape of Table 10 of the paper, but with a column per *system* instead of per input composition. The dialogue is chosen by the data: the one with the most rows where ProCL is correct on every seed while at least two baselines are wrong on every seed. Each cell is the modal prediction over the 5 seeds; **bold** marks a system correct on all 5, and `(k/5)` marks partial agreement.

### IEMOCAP — dialogue Ses05F_script03_1

| utterance | gold | ProCL (ours) | generative | SPCL-CL-ERC | EmoBERTa |
|---|---|---|---|---|---|
| *u3* **ELIZABETH:** “Oh, it sent shivers up my spine.” | `excited` | **excited** | **excited** | excited (4/5) | **excited** |
| *A:* high-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise. · *V:* Upper lip raiser 2.59, Lip corner puller 2.09, Cheek raiser 1.82, Dimpler 1.43 | |  |  |  |  | |
| *u4* **ELIZABETH:** “Behave exquisitely.” | `excited` | **excited** | **excited** | happy (1/5) | happy |
| *A:* moderate-pitched, moderately expressive speech with high energy, stable voice, rough tone, and moderate background noise. · *V:* Lip corner puller 2.52, Upper lip raiser 2.14, Cheek raiser 1.76, Lips part 1.06 | |  |  |  |  | |
| *u5* **WILLIAM:** “With the most perfect poise.” | `excited` | **excited** | happy (1/5) | happy | happy |
| *A:* low-pitched, moderately expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and noticeable background noise. · *V:* Dimpler 1.98, Lips part 1.57, Blink 1.20, Upper lid raiser 0.87 | |  |  |  |  | |
| *u6* **ELIZABETH:** “Yes, I shall probably do a Court Curtsey.” | `excited` | **excited** | **excited** | happy | happy |
| *A:* high-pitched, stable speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise. · *V:* Upper lip raiser 2.62, Dimpler 2.58, Lip corner puller 2.43, Cheek raiser 1.93 | |  |  |  |  | |
| *u7* **ELIZABETH:** “The whole business is really rather ridiculous.” | `neutral` | excited | excited | happy | happy |
| *A:* moderate-pitched, moderately expressive speech with moderate energy, stable voice, clear tone, and moderate background noise. · *V:* Upper lip raiser 2.28, Cheek raiser 1.89, Chin raiser 1.58, Lip corner puller 1.41 | |  |  |  |  | |
| *u8* **ELIZABETH:** “Meaning exactly that.” | `neutral` | happy | happy | happy | happy |
| *A:* moderate-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise. · *V:* Lip stretcher 1.68, Chin raiser 1.04, Upper lip raiser 0.87, Cheek raiser 0.83 | |  |  |  |  | |
| *u9* **WILLIAM:** “What does it all mean?  That's what I asked myself in my ceaseless quest for ultimate truth.  Dear God, what does it all mean?” | `excited` | frustrated | happy | happy (1/5) | happy |
| *A:* low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise. · *V:* Lip corner depressor 2.04, Dimpler 1.98, Lips part 1.67, Upper lip raiser 1.14 | |  |  |  |  | |
| *u10* **ELIZABETH:** “Who's they?” | `neutral` | happy | neutral (4/5) | excited | excited (2/5) |
| *A:* high-pitched, stable speech with low energy, shaky voice, clear tone, and minimal background noise. · *V:* Lips part 1.50, Upper lip raiser 1.17, Cheek raiser 0.92, Lip corner puller 0.91 | |  |  |  |  | |
| *u11* **WILLIAM:** “All the futile mortals who try to make life unbearable.  Laugh at them.  Be flippant.  Laugh at everything, all their sacred shibboleths.  Flippancy brings out the acid in their damned sweetness and light.” | `excited` | **excited** | angry (2/5) | happy (1/5) | excited (3/5) |
| *A:* low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise. · *V:* Dimpler 2.07, Lips part 1.82, Chin raiser 1.74, Brow lowerer 1.68 | |  |  |  |  | |

Rows where ProCL is correct on all 5 seeds while at least two baselines are wrong on all 5: **2** of 9; on none of them is every baseline wrong.

### MELD — dialogue 1277

| utterance | gold | ProCL (ours) | generative | SPCL-CL-ERC | EmoBERTa |
|---|---|---|---|---|---|
| *u0* **Ticket Counter Attendant:** “This is the final boarding call for Flight 664 to Yemen.” | `neutral` | **neutral** | **neutral** | **neutral** | **neutral** |
| *A:* moderate-pitched, stable speech with high energy, stable voice, slightly rough tone, and noticeable background noise. · *V:* Lip corner depressor 2.27, Jaw drop 1.73, Chin raiser 1.45, Brow lowerer 1.07 | |  |  |  |  | |
| *u1* **Chandler:** “Well, I-I guess I gotta go.” | `sadness` | **sadness** | **sadness** | neutral | neutral |
| *A:* moderate-pitched, stable speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise. · *V:* Upper lip raiser 1.51, Brow lowerer 1.42 | |  |  |  |  | |
| *u2* **Janice:** “Oh, my Bing-a-ling. Ill wait for you. Do you even know how long youre going to be gone?” | `sadness` | sadness (4/5) | **sadness** | sadness (2/5) | sadness (2/5) |
| *A:* high-pitched, moderately expressive speech with moderate energy, slightly unstable voice, clear tone, and minimal background noise. · *V:* Lip corner depressor 3.02, Lip tightener 2.93, Jaw drop 2.76, Chin raiser 2.68 | |  |  |  |  | |
| *u3* **Chandler:** “Well, just until we find an energy source to replace fuel.” | `neutral` | **neutral** | **neutral** | **neutral** | **neutral** |
| *A:* low-pitched, stable speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise. · *V:* Lips part 3.49, Upper lip raiser 2.97, Lid tightener 1.90, Dimpler 1.81 | |  |  |  |  | |
| *u4* **Janice:** “Oh. Well, Ill right you everyday.  15 Yemen Road, Yemen.” | `neutral` | sadness (2/5) | **neutral** | **neutral** | **neutral** |
| *A:* high-pitched, stable speech with moderate energy, slightly unstable voice, slightly rough tone, and minimal background noise. · *V:* Chin raiser 3.15, Upper lip raiser 1.88, Lip corner puller 1.54, Lid tightener 1.42 | |  |  |  |  | |
| *u5* **Chandler:** “Okay, good-bye. Good-bye.” | `sadness` | **sadness** | neutral (1/5) | neutral | neutral |
| *A:* low-pitched, highly expressive speech with high energy, stable voice, clear tone, and moderate background noise. · *V:* Upper lip raiser 3.12, Lips part 2.64, Lid tightener 2.35, Cheek raiser 1.97 | |  |  |  |  | |
| *u6* **Janice:** “Chandler?” | `neutral` | fear | **neutral** | surprise (2/5) | neutral (4/5) |
| *A:* high-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise. · *V:* Lips part 1.82, Upper lip raiser 1.06, Inner brow raiser 0.83 | |  |  |  |  | |
| *u7* **Chandler:** “No!” | `anger` | **anger** | **anger** | fear (1/5) | anger (3/5) |
| *A:* moderate-pitched, highly expressive speech with high energy, shaky voice, clear tone, and noticeable background noise. · *V:* Jaw drop 3.63, Lips part 3.12, Brow lowerer 1.85, Dimpler 1.00 | |  |  |  |  | |
| *u8* **Janice:** “Chandler!” | `surprise` | joy (1/5) | anger | surprise (4/5) | surprise (4/5) |
| *A:* low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise. · *V:* Jaw drop 5.00, Brow lowerer 1.73, Upper lip raiser 1.46, Dimpler 1.23 | |  |  |  |  | |

Rows where ProCL is correct on all 5 seeds while at least two baselines are wrong on all 5: **2** of 9; on none of them is every baseline wrong.

## IEMOCAP (131 examples)

### IEM-1  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 44

> **WILLIAM:** “Of course, of course she will ... of course she will.  Yeah, don't go and disappear like everyone else after they get married and I never see them again.  That'll make me mad.  You don't want to make me mad.  You know how I get when I get mad.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | no, 0/5 seeds |
| generative | `happy` | no, 0/5 seeds |
| spcl | `angry/excited` | 4/5 seeds |
| emoberta | `angry/happy` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `happy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically negative while the gold label is excited; the comparators answered angry/frustrated, i.e. they took the words at face value, whereas ProCL did not
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer angry/frustrated has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: affect-incongruent (sarcasm-like), emotional continuation, long turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.15), Lip corner depressor (intensity: 1.86), Brow lowerer (intensity: 1.25), Chin raiser (intensity: 1.23), Dimpler (intensity: 0.99)*

### IEM-2  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 9

> **WILLIAM:** “With the worst- with the most perfect poise?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `happy` | no, 0/5 seeds |
| emoberta | `happy/neutral` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/happy` | 4/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically positive while the gold label is excited; the comparators answered happy/neutral, i.e. they took the words at face value, whereas ProCL did not
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: affect-incongruent (sarcasm-like), emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.41), Cheek raiser (intensity: 1.86), Lips part (intensity: 1.59)*

### IEM-3  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 26

> **WILLIAM:** “Horrible thing, I hate it.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `angry/excited` | 1/5 seeds |
| generative | `angry/excited` | 1/5 seeds |
| spcl | `happy/sad` | no, 0/5 seeds |
| emoberta | `angry/happy/neutral/sad` | no, 0/5 seeds |
| mlp_only | `angry/excited` | 3/5 seeds |
| proto_only | `angry/excited/happy` | 2/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically negative while the gold label is excited; the comparators answered angry/sad, i.e. they took the words at face value, whereas ProCL did not
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral/sad on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer angry/sad has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: affect-incongruent (sarcasm-like), emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 1.27), Jaw drop (intensity: 1.26), Outer brow raiser (intensity: 1.15)*

### IEM-4  ·  gold `angry`  ·  dialogue Ses05M_impro04, utterance 34

> **WILLIAM:** “Let me know that's -- that's fine.  You think I have an abrasive vibe, whatever.  You're entitled to your opinion, of course.  Maybe that's why I don't have a job.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 2/5 seeds |
| generative | `frustrated` | no, 0/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `angry/frustrated/neutral` | 1/5 seeds |
| mlp_only | `angry/frustrated` | 4/5 seeds |
| proto_only | `angry` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R1)* surface wording is lexically positive but the gold label is angry, so the lexical cue is actively misleading here
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: affect-incongruent (sarcasm-like), emotional shift, long turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 1.46), Dimpler (intensity: 0.94), Lip corner puller (intensity: 0.82), Lip stretcher (intensity: 0.81)*

### IEM-5  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 47

> **ELIZABETH:** “Sorry.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 3/5 seeds |
| generative | `excited/happy` | 4/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `happy/neutral/sad` | 2/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R1)* surface wording is lexically negative but the gold label is happy, so the lexical cue is actively misleading here
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to happy
- *(R4)* the prosody descriptor sits closer to happy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: affect-incongruent (sarcasm-like), emotional continuation, short generic turn, confusable intensity pair, rare class
- Audio cue: *- high-pitched, highly expressive speech with high energy, stable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.50), Lip corner puller (intensity: 1.92), Cheek raiser (intensity: 1.85), Dimpler (intensity: 1.00), Chin raiser (intensity: 0.86)*

### IEM-6  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 9

> **ELIZABETH:** “oh-”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 1/5 seeds |
| generative | `excited` | no, 0/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `excited/neutral` | no, 0/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `excited/happy` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to happy
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair, rare class
- Audio cue: *- high-pitched, highly expressive speech with low energy, slightly unstable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.90), Lid tightener (intensity: 1.65), Lip corner depressor (intensity: 1.47), Lip corner puller (intensity: 1.37), Brow lowerer (intensity: 1.11), Dimpler (intensity: 0.99)*

### IEM-7  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 15

> **WILLIAM:** “And I pop up out of the water -- and I had planned it already, you know? I pop up out of the water and I [BREATHING] and I like, grab her hand, you know.  and that In my hand, I've got the ring.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited` | no, 0/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 3/5 seeds |
| proto_only | `excited/happy` | 4/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, moderately expressive speech with high energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip tightener (intensity: 4.09), Lip corner depressor (intensity: 3.99), Chin raiser (intensity: 1.85), Lid tightener (intensity: 1.59)*

### IEM-8  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 16

> **WILLIAM:** “And she's like- she feels it you know and she doesn't know what it is.  And she you know helps me get out and I won't let go of her hand.  And she's like, what are you doing?  I and said, You saved my life, now will you marry me?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 1/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited` | no, 0/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 3.73), Lip corner depressor (intensity: 1.75), Lip corner puller (intensity: 1.21), Lid tightener (intensity: 1.16), Cheek raiser (intensity: 1.03)*

### IEM-9  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 56

> **ELIZABETH:** “That's incredible yeah ,Congratulations.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 1/5 seeds |
| generative | `excited/happy` | 2/5 seeds |
| spcl | `excited` | no, 0/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lip corner depressor (intensity: 1.36), Brow lowerer (intensity: 1.34), Lip corner puller (intensity: 1.17), Dimpler (intensity: 1.03), Chin raiser (intensity: 0.90), Cheek raiser (intensity: 0.89), Lid tightener (intensity: 0.83)*

### IEM-10  ·  gold `happy`  ·  dialogue Ses05M_impro07, utterance 63

> **ELIZABETH:** “You've got a lot- oh, awesome.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 3/5 seeds |
| generative | `excited/happy/neutral` | 1/5 seeds |
| spcl | `excited/neutral` | no, 0/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `excited/happy` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to happy
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Dimpler (intensity: 2.64), Lip stretcher (intensity: 1.59), Brow lowerer (intensity: 1.17)*

### IEM-11  ·  gold `happy`  ·  dialogue Ses05F_script01_3, utterance 7

> **WILLIAM:** “Well the plan was to kind of sneak up on you over a period of a week or so.  But uh- they take it for granted that we're all set.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy/neutral` | 4/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `happy/neutral` | 1/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy/neutral` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/emoberta fell back to neutral, the majority label, rather than committing to happy
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, moderately expressive speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 1.88), Dimpler (intensity: 1.59), Lips part (intensity: 1.38), Brow lowerer (intensity: 1.35), Lip corner depressor (intensity: 1.22), Upper lip raiser (intensity: 1.18)*

### IEM-12  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 67

> **ELIZABETH:** “yeah.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy/neutral` | 4/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `sad` | no, 0/5 seeds |
| emoberta | `happy/neutral` | 3/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to happy
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer sad has the opposite valence sign to happy, not merely the wrong intensity

- Pattern: emotional continuation, short generic turn, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, stable speech with low energy, slightly unstable voice, clear tone, and minimal background noise.*
- Visual cue: *- Cheek raiser (intensity: 1.84), Lip corner puller (intensity: 1.65), Jaw drop (intensity: 1.41), Upper lip raiser (intensity: 1.10)*

### IEM-13  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 10

> **WILLIAM:** “I did it up at Yosemite.  We went camping right like we usually do.  You know we go camping up there all the time.  But, um- the waterfalls had died down a little bit, you know. And so uh- we-I had her climb up.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy` | yes, 5/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited/happy` | 4/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, moderately expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.04), Blink (intensity: 1.80), Upper lip raiser (intensity: 1.65), Lips part (intensity: 1.28), Jaw drop (intensity: 1.00), Cheek raiser (intensity: 0.93), Dimpler (intensity: 0.83)*

### IEM-14  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 11

> **WILLIAM:** “You know- we did some- you know some rock climbing up the waterfalls and went up to this little pool that was up there.  And then, I- it's great. Um- You have to climb this little rock-”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy` | yes, 5/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, stable speech with moderate energy, stable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip corner depressor (intensity: 2.70), Chin raiser (intensity: 2.53), Lips part (intensity: 2.29), Lip tightener (intensity: 1.60), Lip corner puller (intensity: 1.05), Inner brow raiser (intensity: 0.98), Upper lip raiser (intensity: 0.94), Jaw drop (intensity: 0.80)*

### IEM-15  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 13

> **WILLIAM:** “and you can climb it and it's covered in algae you know. So, I wanted her to climb it to go take a picture, like, back in this little waterfall area, and she got back there and she took her picture. And then, I had her come back.  And I was going to do the same thing.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 2/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.04), Lip corner puller (intensity: 1.70), Lips part (intensity: 1.46), Cheek raiser (intensity: 1.45), Chin raiser (intensity: 1.35), Jaw drop (intensity: 1.04), Lid tightener (intensity: 0.97), Lip corner depressor (intensity: 0.87), Inner brow raiser (intensity: 0.*

### IEM-16  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 14

> **WILLIAM:** “Well, instead I climb up on the rock and like I- I didn't do it -- well, I did it on purpose. I made it look like I accidentally did it.  I slipped down into this pool of water, right?  And she freaks out because I slide all the way down this rock.  And um-”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 1/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.45), Cheek raiser (intensity: 1.80), Upper lip raiser (intensity: 1.62), Dimpler (intensity: 1.53), Lid tightener (intensity: 0.98), Lips part (intensity: 0.83), Chin raiser (intensity: 0.82)*

### IEM-17  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 23

> **ELIZABETH:** “Oh, Then you had a whole weekend of camping?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/neutral` | no, 0/5 seeds |
| generative | `excited/happy` | 1/5 seeds |
| spcl | `excited/happy` | 3/5 seeds |
| emoberta | `excited/happy` | 3/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to happy
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, slightly unstable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 1.99), Inner brow raiser (intensity: 1.87), Outer brow raiser (intensity: 1.61), Lip stretcher (intensity: 1.08), Nose wrinkler (intensity: 0.96)*

### IEM-18  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 25

> **ELIZABETH:** “Oh, right. sure [LAUGHTER]”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 1/5 seeds |
| generative | `excited` | no, 0/5 seeds |
| spcl | `excited/happy` | 3/5 seeds |
| emoberta | `excited/happy` | 1/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- high-pitched, highly expressive speech with moderate energy, shaky voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Inner brow raiser (intensity: 2.04), Brow lowerer (intensity: 1.71), Lip stretcher (intensity: 1.10), Outer brow raiser (intensity: 1.09), Cheek raiser (intensity: 0.90), Lip corner puller (intensity: 0.84)*

### IEM-19  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 26

> **WILLIAM:** “It was a lot of fun- It was a lot of fun.  She's great.  And I'm so happy.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited` | no, 0/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `happy` | yes, 5/5 seeds |
| emoberta | `excited/happy` | 4/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.41), Lid tightener (intensity: 1.64), Lip corner puller (intensity: 1.44), Upper lip raiser (intensity: 1.15), Cheek raiser (intensity: 1.01), Blink (intensity: 0.98)*

### IEM-20  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 27

> **ELIZABETH:** “So where are you going to have your wedding?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited` | no, 0/5 seeds |
| generative | `excited/happy` | 1/5 seeds |
| spcl | `excited/happy` | 2/5 seeds |
| emoberta | `excited/happy` | 2/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- high-pitched, moderately expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.35), Chin raiser (intensity: 1.29), Jaw drop (intensity: 1.27), Lip corner depressor (intensity: 1.11), Cheek raiser (intensity: 1.03)*

### IEM-21  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 40

> **WILLIAM:** “She's the one.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy` | yes, 5/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited` | no, 0/5 seeds |
| emoberta | `excited/happy` | 3/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, highly expressive speech with low energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.53), Cheek raiser (intensity: 1.49), Lid tightener (intensity: 1.22), Upper lip raiser (intensity: 0.92), Chin raiser (intensity: 0.88)*

### IEM-22  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 48

> **WILLIAM:** “She wants like eight- She wants like eight kids and I'm like, no, no, no, no, no.  I am like what Let's do maybe three and we'll go with that.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `frustrated` | no, 0/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `excited/happy/neutral` | 2/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R8)* the comparator answer frustrated has the opposite valence sign to happy, not merely the wrong intensity

- Pattern: emotional continuation, long turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 2.02), Upper lip raiser (intensity: 1.51), Jaw drop (intensity: 1.45), Lip corner puller (intensity: 1.11), Lip corner depressor (intensity: 0.84)*

### IEM-23  ·  gold `happy`  ·  dialogue Ses05M_impro03, utterance 55

> **WILLIAM:** “it's great. I'm a lucky man.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited` | no, 0/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `excited/happy` | 3/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, stable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.13), Cheek raiser (intensity: 1.82), Upper lip raiser (intensity: 1.69), Lips part (intensity: 1.35), Dimpler (intensity: 1.33)*

### IEM-24  ·  gold `happy`  ·  dialogue Ses05M_script02_2, utterance 57

> **WILLIAM:** “Or not.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `happy` | yes, 5/5 seeds |
| emoberta | `happy` | yes, 5/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to happy
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair, rare class
- Audio cue: *- low-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.90), Jaw drop (intensity: 1.55), Lips part (intensity: 1.41), Dimpler (intensity: 1.36), Cheek raiser (intensity: 1.04), Lid tightener (intensity: 0.85)*

### IEM-25  ·  gold `happy`  ·  dialogue Ses05F_script01_3, utterance 4

> **ELIZABETH:** “No.  But I'm not going to stay.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy/neutral` | 4/5 seeds |
| generative | `happy/neutral/sad` | 2/5 seeds |
| spcl | `sad` | no, 0/5 seeds |
| emoberta | `happy/sad` | 2/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer sad has the opposite valence sign to happy, not merely the wrong intensity

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, stable speech with low energy, slightly unstable voice, clear tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.81), Lip corner puller (intensity: 2.10), Cheek raiser (intensity: 2.04), Dimpler (intensity: 1.96), Lid tightener (intensity: 0.94), Jaw drop (intensity: 0.90)*

### IEM-26  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 66

> **ELIZABETH:** “Definitely not for a while”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy` | yes, 5/5 seeds |
| generative | `happy/neutral` | 4/5 seeds |
| spcl | `sad` | no, 0/5 seeds |
| emoberta | `happy/sad` | 4/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer sad has the opposite valence sign to happy, not merely the wrong intensity

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- low-pitched, stable speech with moderate energy, stable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Cheek raiser (intensity: 1.95), Lip corner puller (intensity: 1.86), Lid tightener (intensity: 1.52), Dimpler (intensity: 1.37), Lips part (intensity: 0.81)*

### IEM-27  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 68

> **ELIZABETH:** “[LAUGHTER] Good luck.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy/neutral` | 2/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `neutral/sad` | no, 0/5 seeds |
| emoberta | `happy` | yes, 5/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to happy
- *(R4)* the prosody descriptor sits closer to happy than to neutral/sad on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer sad has the opposite valence sign to happy, not merely the wrong intensity

- Pattern: emotional continuation, short generic turn, confusable intensity pair, rare class
- Audio cue: *- high-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.49), Cheek raiser (intensity: 2.29), Lid tightener (intensity: 1.65), Lip corner puller (intensity: 1.63), Dimpler (intensity: 0.94), Chin raiser (intensity: 0.94)*

### IEM-28  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 69

> **WILLIAM:** “[LAUGHTER]”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 1/5 seeds |
| generative | `happy` | yes, 5/5 seeds |
| spcl | `frustrated/sad` | no, 0/5 seeds |
| emoberta | `happy` | yes, 5/5 seeds |
| mlp_only | `happy` | yes, 5/5 seeds |
| proto_only | `excited/happy` | 3/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to happy than to sad on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer frustrated/sad has the opposite valence sign to happy, not merely the wrong intensity

- Pattern: emotional continuation, short generic turn, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Dimpler (intensity: 1.00), Lip corner puller (intensity: 0.84), Jaw drop (intensity: 0.83)*

### IEM-29  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 70

> **WILLIAM:** “Oh, thanks.  I'll need it.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy` | 3/5 seeds |
| generative | `happy/neutral` | 3/5 seeds |
| spcl | `sad` | no, 0/5 seeds |
| emoberta | `excited/happy` | 3/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer sad has the opposite valence sign to happy, not merely the wrong intensity

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lip corner depressor (intensity: 5.00), Dimpler (intensity: 2.30), Upper lip raiser (intensity: 2.18), Lip tightener (intensity: 1.86), Jaw drop (intensity: 1.47), Inner brow raiser (intensity: 1.09)*

### IEM-30  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 71

> **ELIZABETH:** “You won't have trouble, You won't have trouble.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `happy/neutral` | 1/5 seeds |
| generative | `excited/happy` | 4/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `happy/neutral` | 4/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to happy
- *(R4)* the prosody descriptor sits closer to happy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with happy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.49), Cheek raiser (intensity: 2.03), Lip corner puller (intensity: 1.61), Lid tightener (intensity: 0.94), Dimpler (intensity: 0.86)*

### IEM-31  ·  gold `happy`  ·  dialogue Ses05F_impro03, utterance 73

> **WILLIAM:** “just being polite now”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `happy` | yes, 5/5 seeds |
| frozen | `excited/happy/neutral` | 1/5 seeds |
| generative | `happy/neutral` | 4/5 seeds |
| spcl | `frustrated/happy/sad` | 2/5 seeds |
| emoberta | `excited/happy` | 4/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `excited` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to happy than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional continuation, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.76), Lips part (intensity: 1.27), Dimpler (intensity: 1.22), Chin raiser (intensity: 0.96)*

### IEM-32  ·  gold `excited`  ·  dialogue Ses05M_script01_3, utterance 14

> **WILLIAM:** “Oh, Annie, we're gonna live now.  I'm going to make you so happy.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `happy` | no, 0/5 seeds |
| spcl | `happy` | no, 0/5 seeds |
| emoberta | `happy` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner puller/Upper lid raiser/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 2.43), Lip corner puller (intensity: 1.33), Outer brow raiser (intensity: 1.20), Upper lid raiser (intensity: 1.01), Cheek raiser (intensity: 0.95), Lip tightener (intensity: 0.82)*

### IEM-33  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 0

> **WILLIAM:** “I wonder.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `happy/neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `excited/happy/neutral` | 2/5 seeds |
| proto_only | `excited/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with moderate energy, shaky voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.11), Lip corner puller (intensity: 1.04), Jaw drop (intensity: 0.80)*

### IEM-34  ·  gold `excited`  ·  dialogue Ses05M_script02_1, utterance 11

> **WILLIAM:** “Do you want my jacket?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer frustrated has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- No significant facial expressions detected.*

### IEM-35  ·  gold `frustrated`  ·  dialogue Ses05F_impro05, utterance 45

> **WILLIAM:** “That's what the cost of the ticket was for.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `frustrated/neutral` | 3/5 seeds |
| proto_only | `frustrated/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lid tightener, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Lid tightener (intensity: 1.86), Chin raiser (intensity: 1.56), Lip corner depressor (intensity: 1.11), Lip stretcher (intensity: 1.00)*

### IEM-36  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 16

> **WILLIAM:** “It all depends on how well we played.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `happy/neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `happy/neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/happy` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Brow lowerer (intensity: 2.26), Blink (intensity: 1.91), Lip stretcher (intensity: 1.59), Inner brow raiser (intensity: 1.33), Lips part (intensity: 1.07), Chin raiser (intensity: 0.91), Lid tightener (intensity: 0.85)*

### IEM-37  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 27

> **WILLIAM:** “How long did that row last?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/neutral` | 3/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `happy/neutral` | no, 0/5 seeds |
| emoberta | `happy/neutral` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 1.57), Lip corner depressor (intensity: 1.20), Dimpler (intensity: 1.01)*

### IEM-38  ·  gold `sad`  ·  dialogue Ses05F_impro04, utterance 76

> **ELIZABETH:** “Would you be willing to make some more calls on my behalf? I won't--I won't make you look bad.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `frustrated/neutral/sad` | 2/5 seeds |
| generative | `frustrated/neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `frustrated/sad` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl fell back to neutral, the majority label, rather than committing to sad
- *(R3)* the comparator error stays inside the frustrated/sad intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to sad than to frustrated/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 1.57), Upper lip raiser (intensity: 1.22), Lips part (intensity: 0.97)*

### IEM-39  ·  gold `frustrated`  ·  dialogue Ses05F_script01_2, utterance 10

> **WILLIAM:** “How do you know why she's waited?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated/neutral` | 2/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Dimpler/Lid tightener, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 1.10), Dimpler (intensity: 1.01), Lid tightener (intensity: 0.92), Inner brow raiser (intensity: 0.85)*

### IEM-40  ·  gold `sad`  ·  dialogue Ses05M_script01_1, utterance 0

> **ELIZABETH:** “What's he going to say?  Maybe we should tell him before he sees it.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `sad` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to sad
- *(R4)* the prosody descriptor sits closer to sad than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sad, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 3.60), Lips part (intensity: 1.86), Lid tightener (intensity: 1.31), Brow lowerer (intensity: 1.28)*

### IEM-41  ·  gold `sad`  ·  dialogue Ses05M_script01_1, utterance 1

> **ELIZABETH:** “When?  I was the first one up.  He was still in bed.  How could he have seen it?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `sad` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | no, 0/5 seeds |
| emoberta | `excited/neutral` | no, 0/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to sad
- *(R3)* the comparator error stays inside the frustrated/sad intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to sad than to excited/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sad, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer excited has the opposite valence sign to sad, not merely the wrong intensity

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, shaky voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.29), Brow lowerer (intensity: 1.19), Lid tightener (intensity: 1.19), Upper lip raiser (intensity: 1.00), Cheek raiser (intensity: 0.94), Dimpler (intensity: 0.84), Chin raiser (intensity: 0.81)*

### IEM-42  ·  gold `angry`  ·  dialogue Ses05M_script01_1, utterance 33

> **WILLIAM:** “So what?  I'm not fast with women.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `frustrated` | no, 0/5 seeds |
| generative | `angry/frustrated` | 1/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `angry/frustrated` | 4/5 seeds |
| proto_only | `angry` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lid tightener, conventionally read as consistent with angry, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 2.10), Lip corner puller (intensity: 1.39), Cheek raiser (intensity: 1.22), Lips part (intensity: 1.17), Upper lip raiser (intensity: 1.09)*

### IEM-43  ·  gold `frustrated`  ·  dialogue Ses05M_script01_2, utterance 9

> **WILLIAM:** “How do you know why she's waited?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 4/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.19), Chin raiser (intensity: 0.98)*

### IEM-44  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 6

> **ELIZABETH:** “It was bound to happen sooner or later.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `happy/neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `excited/happy` | 2/5 seeds |
| emoberta | `excited/happy` | 3/5 seeds |
| mlp_only | `excited/happy` | 1/5 seeds |
| proto_only | `happy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 2.04), Jaw drop (intensity: 1.84), Brow lowerer (intensity: 1.53), Lip corner puller (intensity: 1.10), Lips part (intensity: 1.09), Dimpler (intensity: 0.93)*

### IEM-45  ·  gold `frustrated`  ·  dialogue Ses05M_script02_1, utterance 24

> **WILLIAM:** “For real?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `excited/neutral` | no, 0/5 seeds |
| generative | `excited/neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | 1/5 seeds |
| emoberta | `excited/neutral` | no, 0/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/emoberta fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to excited/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer excited has the opposite valence sign to frustrated, not merely the wrong intensity

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with low energy, shaky voice, clear tone, and moderate background noise.*
- Visual cue: *- Dimpler (intensity: 0.90), Chin raiser (intensity: 0.89), Blink (intensity: 0.82)*

### IEM-46  ·  gold `sad`  ·  dialogue Ses05F_script01_1, utterance 1

> **WILLIAM:** “He saw it.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `neutral/sad` | 3/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `neutral/sad` | 4/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to sad
- *(R5)* the visual block contains Lip corner depressor, conventionally read as consistent with sad, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, shaky voice, clear tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 1.29), Upper lid raiser (intensity: 1.02), Dimpler (intensity: 0.99), Outer brow raiser (intensity: 0.83), Lip corner depressor (intensity: 0.81)*

### IEM-47  ·  gold `sad`  ·  dialogue Ses05F_script01_1, utterance 3

> **WILLIAM:** “Around Four this morning, and there was a crack and I looked out.  We're standing right there when I cracked.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `neutral/sad` | 2/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `neutral/sad` | 3/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to sad
- *(R5)* the visual block contains Lip corner depressor, conventionally read as consistent with sad, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 1.75), Dimpler (intensity: 1.73), Chin raiser (intensity: 1.38), Lips part (intensity: 1.37), Lip corner depressor (intensity: 1.01)*

### IEM-48  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 58

> **WILLIAM:** “Oh yeah, of course.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `excited/neutral` | 2/5 seeds |
| spcl | `excited/happy` | 3/5 seeds |
| emoberta | `happy` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `happy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 4.20), Lips part (intensity: 1.06), Chin raiser (intensity: 0.95), Lid tightener (intensity: 0.80)*

### IEM-49  ·  gold `angry`  ·  dialogue Ses05F_script01_2, utterance 22

> **ELIZABETH:** “Only last week, another boy turned up in Detroit, been missing longer than Larry, you read it yourself.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry` | yes, 5/5 seeds |
| generative | `angry` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `angry` | yes, 5/5 seeds |
| proto_only | `angry` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.58), Jaw drop (intensity: 1.52), Lip stretcher (intensity: 1.23), Chin raiser (intensity: 1.03), Lips part (intensity: 0.88), Lip corner depressor (intensity: 0.85)*

### IEM-50  ·  gold `angry`  ·  dialogue Ses05F_script01_2, utterance 26

> **ELIZABETH:** “I can't help it!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry` | yes, 5/5 seeds |
| generative | `angry` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `angry` | yes, 5/5 seeds |
| proto_only | `angry` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.61), Upper lip raiser (intensity: 0.80)*

### IEM-51  ·  gold `excited`  ·  dialogue Ses05F_impro07, utterance 38

> **WILLIAM:** “You can't make fun of me because I'm not going to school, though, because I'm going to be working though.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `excited/happy` | 4/5 seeds |
| emoberta | `excited/neutral` | 4/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `excited/happy` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative fell back to neutral, the majority label, rather than committing to excited
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.72), Lips part (intensity: 2.30), Brow lowerer (intensity: 1.26), Lid tightener (intensity: 0.93)*

### IEM-52  ·  gold `sad`  ·  dialogue Ses05F_script02_2, utterance 31

> **ELIZABETH:** “No.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `sad` | yes, 5/5 seeds |
| generative | `sad` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the frustrated/sad intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 1.11), Upper lip raiser (intensity: 0.91)*

### IEM-53  ·  gold `frustrated`  ·  dialogue Ses05M_script01_2, utterance 6

> **WILLIAM:** “Well, so what?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | 1/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `frustrated/neutral` | 4/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/emoberta fell back to neutral, the majority label, rather than committing to frustrated
- *(R5)* the visual block contains Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Outer brow raiser (intensity: 2.20), Inner brow raiser (intensity: 1.50), Chin raiser (intensity: 1.08), Dimpler (intensity: 0.87), Lip corner puller (intensity: 0.86)*

### IEM-54  ·  gold `angry`  ·  dialogue Ses05M_script01_2, utterance 19

> **ELIZABETH:** “You above all have got to believe.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry` | yes, 5/5 seeds |
| generative | `angry` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `angry` | yes, 5/5 seeds |
| proto_only | `angry/frustrated` | 3/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Brow lowerer/Lid tightener, conventionally read as consistent with angry, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 2.03), Lips part (intensity: 1.73), Brow lowerer (intensity: 1.21), Dimpler (intensity: 1.19), Chin raiser (intensity: 0.84), Lid tightener (intensity: 0.83)*

### IEM-55  ·  gold `frustrated`  ·  dialogue Ses05F_impro01, utterance 23

> **WILLIAM:** “I am a very compassionate person, and I'm offended that you imply that I'm not.  Of course, I'm compassionate.  Look, I work in the D.M.V..  What do you think I am?  Go wait in line two A.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 4/5 seeds |
| generative | `angry/frustrated` | 1/5 seeds |
| spcl | `angry` | no, 0/5 seeds |
| emoberta | `angry/frustrated` | 2/5 seeds |
| mlp_only | `angry/frustrated` | 2/5 seeds |
| proto_only | `angry` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to frustrated than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 1.59), Chin raiser (intensity: 1.53), Dimpler (intensity: 1.39), Upper lip raiser (intensity: 0.92), Lips part (intensity: 0.83)*

### IEM-56  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 1

> **ELIZABETH:** “what, Nobody knows we are here except Freda and she wouldn't ring up.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | no, 0/5 seeds |
| emoberta | `excited` | yes, 5/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `excited/happy/neutral/sad` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl fell back to neutral, the majority label, rather than committing to excited
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer frustrated has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 3.11), Lips part (intensity: 2.19), Dimpler (intensity: 1.81), Cheek raiser (intensity: 1.36), Lip corner puller (intensity: 1.20), Chin raiser (intensity: 0.95)*

### IEM-57  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 14

> **WILLIAM:** “Um What does it all mean?  That's what I ask myself in my endless quest for ultimate truth.  Dear God, what does it all mean?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/happy` | 4/5 seeds |
| generative | `happy` | no, 0/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `happy/neutral` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 3/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 1.59), Cheek raiser (intensity: 1.30), Lid tightener (intensity: 1.26), Upper lip raiser (intensity: 1.22), Lip corner puller (intensity: 1.16), Lip tightener (intensity: 0.82)*

### IEM-58  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 30

> **WILLIAM:** “I don't care what you do.  See, you could paint your body bright green and and run naked through the Place Vendome and run with every man in the world and I shan't say a word.  As long as I know that you love me best.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited/happy` | 4/5 seeds |
| spcl | `happy` | no, 0/5 seeds |
| emoberta | `happy/neutral` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/happy` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, long turn, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 3.45), Lip corner puller (intensity: 1.29), Lip corner depressor (intensity: 1.28), Cheek raiser (intensity: 1.23), Lid tightener (intensity: 1.22)*

### IEM-59  ·  gold `frustrated`  ·  dialogue Ses05F_impro05, utterance 37

> **WILLIAM:** “Obviously ma'am.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated/neutral` | 3/5 seeds |
| generative | `frustrated/neutral` | 3/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `frustrated/neutral` | 4/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl/emoberta fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lid tightener/Brow lowerer, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.59), Lid tightener (intensity: 1.56), Chin raiser (intensity: 1.50), Brow lowerer (intensity: 0.90)*

### IEM-60  ·  gold `frustrated`  ·  dialogue Ses05F_impro05, utterance 75

> **ELIZABETH:** “This is ridiculous.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 1/5 seeds |
| generative | `angry` | no, 0/5 seeds |
| spcl | `angry` | no, 0/5 seeds |
| emoberta | `angry/frustrated` | 1/5 seeds |
| mlp_only | `angry/frustrated` | 4/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to frustrated than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lips part (intensity: 1.21), Upper lip raiser (intensity: 1.03), Brow lowerer (intensity: 0.84)*

### IEM-61  ·  gold `excited`  ·  dialogue Ses05M_impro07, utterance 31

> **WILLIAM:** “I don't- you know ,I feel the same way, you know what I mean.  And everybody says a lot of other crap you know, they don't know what they are talking about anyway.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `angry/neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `excited/sad` | 3/5 seeds |
| emoberta | `excited/frustrated` | 3/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative fell back to neutral, the majority label, rather than committing to excited
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R8)* the comparator answer angry has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional shift, long turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 2.77), Upper lip raiser (intensity: 1.70), Cheek raiser (intensity: 1.59), Lip corner puller (intensity: 1.20)*

### IEM-62  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 5

> **WILLIAM:** “With the most perfect poise.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/neutral` | 2/5 seeds |
| generative | `excited/happy` | 1/5 seeds |
| spcl | `happy` | no, 0/5 seeds |
| emoberta | `happy` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Upper lid raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Dimpler (intensity: 1.98), Lips part (intensity: 1.57), Blink (intensity: 1.20), Upper lid raiser (intensity: 0.87)*

### IEM-63  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 6

> **ELIZABETH:** “Yes, I shall probably do a Court Curtsey.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `happy` | no, 0/5 seeds |
| emoberta | `happy` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/happy` | 3/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.62), Dimpler (intensity: 2.58), Lip corner puller (intensity: 2.43), Cheek raiser (intensity: 1.93), Chin raiser (intensity: 0.89), Brow lowerer (intensity: 0.82)*

### IEM-64  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 17

> **ELIZABETH:** “Yeah.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited/happy` | 1/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `happy/neutral` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl/emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, shaky voice, clear tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.74), Cheek raiser (intensity: 2.29), Lip corner puller (intensity: 2.20), Chin raiser (intensity: 1.68), Dimpler (intensity: 1.60), Lid tightener (intensity: 1.44), Outer brow raiser (intensity: 0.90)*

### IEM-65  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 51

> **WILLIAM:** “Perfect, okay, good. "sigh"”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| spcl | `angry/happy` | no, 0/5 seeds |
| emoberta | `happy/neutral` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer angry has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip corner depressor (intensity: 3.33), Chin raiser (intensity: 3.27), Outer brow raiser (intensity: 3.22), Lip stretcher (intensity: 3.12), Nose wrinkler (intensity: 1.72), Lip tightener (intensity: 1.05)*

### IEM-66  ·  gold `excited`  ·  dialogue Ses05M_impro03, utterance 35

> **WILLIAM:** “Of course.  We'll go out to dinner later this week.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited/happy/neutral` | 2/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `happy` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.99), Cheek raiser (intensity: 1.96), Upper lip raiser (intensity: 1.68), Lips part (intensity: 0.90)*

### IEM-67  ·  gold `frustrated`  ·  dialogue Ses05F_impro04, utterance 63

> **ELIZABETH:** “It's just like- it's a matter of-”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `frustrated` | yes, 5/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.53), Chin raiser (intensity: 1.29)*

### IEM-68  ·  gold `sad`  ·  dialogue Ses05M_script01_1b, utterance 5

> **WILLIAM:** “Yes, yes he is.  I don't know the meaning in it.  But I know one thing, mom, we made a terrible mistake with Dad.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `frustrated/sad` | 4/5 seeds |
| generative | `sad` | yes, 5/5 seeds |
| spcl | `frustrated/sad` | 2/5 seeds |
| emoberta | `frustrated/neutral` | no, 0/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to sad
- *(R3)* the comparator error stays inside the frustrated/sad intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to sad than to frustrated on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 1.02), Jaw drop (intensity: 1.01), Outer brow raiser (intensity: 0.86)*

### IEM-69  ·  gold `frustrated`  ·  dialogue Ses05M_script01_1b, utterance 12

> **ELIZABETH:** “What do you want me to do?  I mean, You're old enough to know your own mind.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 4/5 seeds |
| generative | `angry` | no, 0/5 seeds |
| spcl | `angry/frustrated` | 3/5 seeds |
| emoberta | `angry/frustrated` | 1/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to frustrated than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.89), Dimpler (intensity: 1.76), Outer brow raiser (intensity: 1.38), Cheek raiser (intensity: 1.04), Lips part (intensity: 0.98)*

### IEM-70  ·  gold `frustrated`  ·  dialogue Ses05M_script01_1b, utterance 23

> **WILLIAM:** “So what, I'm not fast with women?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `angry` | no, 0/5 seeds |
| spcl | `frustrated` | yes, 5/5 seeds |
| emoberta | `frustrated` | yes, 5/5 seeds |
| mlp_only | `angry/frustrated` | 4/5 seeds |
| proto_only | `angry/frustrated` | 1/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to frustrated than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lid tightener/Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.82), Lip corner puller (intensity: 1.42), Lid tightener (intensity: 1.38), Lips part (intensity: 1.28), Dimpler (intensity: 1.16), Blink (intensity: 0.93)*

### IEM-71  ·  gold `angry`  ·  dialogue Ses05F_script01_2, utterance 17

> **ELIZABETH:** “Because if he's not coming back, then I'll kill myself.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry` | yes, 5/5 seeds |
| generative | `angry` | yes, 5/5 seeds |
| spcl | `angry/frustrated` | 1/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `angry` | yes, 5/5 seeds |
| proto_only | `angry` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 2.14), Upper lip raiser (intensity: 1.16), Lips part (intensity: 0.86)*

### IEM-72  ·  gold `angry`  ·  dialogue Ses05M_script01_1, utterance 44

> **WILLIAM:** “Yes.  On this, I would.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 4/5 seeds |
| generative | `angry` | yes, 5/5 seeds |
| spcl | `angry/neutral` | 1/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |
| mlp_only | `angry` | yes, 5/5 seeds |
| proto_only | `angry/frustrated` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to angry
- *(R4)* the prosody descriptor sits closer to angry than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.54), Chin raiser (intensity: 1.06), Nose wrinkler (intensity: 0.80)*

### IEM-73  ·  gold `frustrated`  ·  dialogue Ses05F_impro08, utterance 40

> **WILLIAM:** “Because I paid it on time.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | 3/5 seeds |
| emoberta | `angry/frustrated/neutral` | 2/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Dimpler/Brow lowerer, conventionally read as consistent with frustrated, after discarding units that speech itself produces

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 3.41), Lips part (intensity: 2.45), Dimpler (intensity: 2.02), Brow lowerer (intensity: 0.97)*

### IEM-74  ·  gold `excited`  ·  dialogue Ses05F_impro07, utterance 39

> **ELIZABETH:** “[LAUGHTER] Oh, I'm going to be working too, I mean.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `happy/neutral` | no, 0/5 seeds |
| emoberta | `excited` | yes, 5/5 seeds |
| mlp_only | `excited/happy` | 4/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to happy/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.24), Cheek raiser (intensity: 2.01), Lip corner puller (intensity: 1.89), Dimpler (intensity: 1.64), Lip stretcher (intensity: 1.53), Jaw drop (intensity: 1.50)*

### IEM-75  ·  gold `sad`  ·  dialogue Ses05F_impro06, utterance 14

> **WILLIAM:** “There's no reason for it.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `neutral/sad` | 1/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `sad` | yes, 5/5 seeds |
| emoberta | `frustrated/neutral/sad` | 1/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to sad
- *(R4)* the prosody descriptor sits closer to sad than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer/Lip corner depressor, conventionally read as consistent with sad, after discarding units that speech itself produces

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 2.19), Lip stretcher (intensity: 1.64), Brow lowerer (intensity: 1.51), Lip corner depressor (intensity: 1.06)*

### IEM-76  ·  gold `sad`  ·  dialogue Ses05F_impro06, utterance 30

> **WILLIAM:** “Of course not.  You have no idea what it's like to lose a kid.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `neutral/sad` | 4/5 seeds |
| generative | `sad` | yes, 5/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral/sad` | 4/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to sad
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sad, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 2.85), Brow lowerer (intensity: 1.97), Lips part (intensity: 1.20), Chin raiser (intensity: 0.98)*

### IEM-77  ·  gold `sad`  ·  dialogue Ses05M_impro02, utterance 5

> **WILLIAM:** “I know.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `sad` | yes, 5/5 seeds |
| generative | `frustrated/sad` | 4/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated/sad` | 4/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the frustrated/sad intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to sad than to frustrated on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sad, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.00), Dimpler (intensity: 1.80), Cheek raiser (intensity: 1.40), Lid tightener (intensity: 1.15), Brow lowerer (intensity: 0.93), Lips part (intensity: 0.88)*

### IEM-78  ·  gold `sad`  ·  dialogue Ses05M_impro02, utterance 13

> **ELIZABETH:** “Well, they're so young.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `sad` | yes, 5/5 seeds |
| generative | `sad` | yes, 5/5 seeds |
| spcl | `neutral/sad` | 3/5 seeds |
| emoberta | `frustrated/neutral` | no, 0/5 seeds |
| mlp_only | `sad` | yes, 5/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to sad
- *(R3)* the comparator error stays inside the frustrated/sad intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to sad than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sad, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, shaky voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 2.04), Brow lowerer (intensity: 2.00), Lid tightener (intensity: 1.29), Lips part (intensity: 1.01), Lip corner puller (intensity: 0.89), Upper lip raiser (intensity: 0.86)*

### IEM-79  ·  gold `frustrated`  ·  dialogue Ses05M_script02_2, utterance 9

> **ELIZABETH:** “I just - We just have different ideas of what this night is suppose to look like.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 4/5 seeds |
| generative | `angry/frustrated` | 1/5 seeds |
| spcl | `angry` | no, 0/5 seeds |
| emoberta | `angry/frustrated` | 2/5 seeds |
| mlp_only | `angry/frustrated` | 3/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to frustrated than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer/Lid tightener/Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.21), Brow lowerer (intensity: 1.55), Lid tightener (intensity: 1.19), Dimpler (intensity: 1.16), Lips part (intensity: 1.09), Cheek raiser (intensity: 0.87)*

### IEM-80  ·  gold `frustrated`  ·  dialogue Ses05M_script02_2, utterance 19

> **WILLIAM:** “I'm trying to work this backwards.  But I can't seem to pinpoint the time where everything went wrong here.  Okay, so --”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `frustrated/neutral` | 4/5 seeds |
| emoberta | `frustrated/neutral` | 4/5 seeds |
| mlp_only | `frustrated/neutral` | 3/5 seeds |
| proto_only | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* proto_only fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 1.81), Jaw drop (intensity: 1.14), Chin raiser (intensity: 0.96), Lip stretcher (intensity: 0.95)*

### IEM-81  ·  gold `sad`  ·  dialogue Ses05M_script02_2, utterance 42

> **WILLIAM:** “I'm trying the best I can.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sad` | yes, 5/5 seeds |
| frozen | `frustrated` | no, 0/5 seeds |
| generative | `sad` | yes, 5/5 seeds |
| spcl | `frustrated/sad` | 4/5 seeds |
| emoberta | `frustrated/sad` | 1/5 seeds |
| mlp_only | `neutral/sad` | 4/5 seeds |
| proto_only | `sad` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the frustrated/sad intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to sad than to frustrated on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.07), Lips part (intensity: 1.20), Dimpler (intensity: 1.00), Cheek raiser (intensity: 0.99), Upper lip raiser (intensity: 0.97), Jaw drop (intensity: 0.90)*

### IEM-82  ·  gold `frustrated`  ·  dialogue Ses05F_script02_2, utterance 38

> **ELIZABETH:** “I want something to turn out the way it is suppose to turn out.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 1/5 seeds |
| generative | `angry` | no, 0/5 seeds |
| spcl | `angry/frustrated` | 4/5 seeds |
| emoberta | `angry/frustrated` | 4/5 seeds |
| mlp_only | `angry/frustrated` | 4/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.60), Lips part (intensity: 1.50), Upper lip raiser (intensity: 1.00), Lip corner puller (intensity: 0.93)*

### IEM-83  ·  gold `frustrated`  ·  dialogue Ses05M_script01_2, utterance 8

> **WILLIAM:** “Now listen.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `frustrated` | yes, 5/5 seeds |
| emoberta | `frustrated/neutral` | 4/5 seeds |
| mlp_only | `frustrated/neutral` | 4/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to frustrated

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Outer brow raiser (intensity: 1.82), Chin raiser (intensity: 0.99), Inner brow raiser (intensity: 0.92), Lip corner puller (intensity: 0.90)*

### IEM-84  ·  gold `frustrated`  ·  dialogue Ses05F_impro01, utterance 20

> **ELIZABETH:** “I don't have time for this today, and-”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `frustrated` | yes, 5/5 seeds |
| emoberta | `frustrated` | yes, 5/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `angry` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.74), Lips part (intensity: 1.63), Upper lip raiser (intensity: 1.42), Lip corner puller (intensity: 0.84), Chin raiser (intensity: 0.80)*

### IEM-85  ·  gold `frustrated`  ·  dialogue Ses05F_impro01, utterance 24

> **WILLIAM:** “Don't ask me to have somebody else come over here and move you myself.  I can't come back over there.  I'll get security if you need me to.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `angry/frustrated` | 1/5 seeds |
| spcl | `angry` | no, 0/5 seeds |
| emoberta | `angry/frustrated` | 2/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `angry/frustrated` | 2/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to frustrated than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 4.61), Chin raiser (intensity: 4.60), Lip stretcher (intensity: 4.45), Upper lip raiser (intensity: 1.52), Blink (intensity: 1.39), Lips part (intensity: 1.28)*

### IEM-86  ·  gold `angry`  ·  dialogue Ses05F_impro01, utterance 34

> **ELIZABETH:** “Why not?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry` | yes, 5/5 seeds |
| generative | `angry` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `angry/frustrated` | 1/5 seeds |
| mlp_only | `angry` | yes, 5/5 seeds |
| proto_only | `angry` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to angry than to frustrated on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.57), Upper lip raiser (intensity: 1.13), Lips part (intensity: 1.03), Lip corner puller (intensity: 1.01)*

### IEM-87  ·  gold `frustrated`  ·  dialogue Ses05F_impro01, utterance 39

> **WILLIAM:** “I don't know who told you that but they were wrong.  I'm sorry.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated/neutral` | 3/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `frustrated/neutral` | 4/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer/Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 2.18), Lips part (intensity: 1.35), Outer brow raiser (intensity: 1.28), Brow lowerer (intensity: 1.22), Jaw drop (intensity: 1.04), Upper lip raiser (intensity: 1.03), Dimpler (intensity: 1.02), Inner brow raiser (intensity: 0.86)*

### IEM-88  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 18

> **WILLIAM:** “All the futile mortals who try to make life unbearable.  Laugh at them, Be flippant.  Laugh at everything, all their sacred shibboleths.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `angry/excited` | 1/5 seeds |
| generative | `angry/neutral` | no, 0/5 seeds |
| spcl | `excited/happy/neutral` | 2/5 seeds |
| emoberta | `excited/neutral` | 2/5 seeds |
| mlp_only | `angry/excited/neutral` | 3/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to excited
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R8)* the comparator answer angry has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 2.16), Lip corner puller (intensity: 1.49), Cheek raiser (intensity: 1.27), Outer brow raiser (intensity: 1.14), Lips part (intensity: 1.06), Nose wrinkler (intensity: 1.00), Dimpler (intensity: 0.98)*

### IEM-89  ·  gold `excited`  ·  dialogue Ses05M_script03_1, utterance 21

> **WILLIAM:** “Certainly you must.  We are figures of fun all right.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `excited/happy/neutral` | 3/5 seeds |
| emoberta | `happy/neutral` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.29), Cheek raiser (intensity: 1.44), Dimpler (intensity: 1.32), Lips part (intensity: 0.95), Upper lip raiser (intensity: 0.90), Lip corner depressor (intensity: 0.81)*

### IEM-90  ·  gold `frustrated`  ·  dialogue Ses05M_impro01, utterance 18

> **WILLIAM:** “Might as well get started now? but Just take this one.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `angry/frustrated` | 2/5 seeds |
| spcl | `angry` | no, 0/5 seeds |
| emoberta | `angry/frustrated` | 1/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip tightener, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 1.85), Lip corner puller (intensity: 1.25), Lip corner depressor (intensity: 1.15), Lip tightener (intensity: 0.92)*

### IEM-91  ·  gold `frustrated`  ·  dialogue Ses05M_impro01, utterance 28

> **WILLIAM:** “Shh...I know you've got the power to do that.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `angry/frustrated` | 2/5 seeds |
| generative | `angry/frustrated` | 1/5 seeds |
| spcl | `angry/frustrated` | 4/5 seeds |
| emoberta | `angry/frustrated` | 1/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `angry` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Dimpler, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with high energy, stable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 1.84), Jaw drop (intensity: 1.81), Dimpler (intensity: 1.59), Lip stretcher (intensity: 1.20)*

### IEM-92  ·  gold `excited`  ·  dialogue Ses05M_script02_1, utterance 17

> **WILLIAM:** “and all that about flopping around, it's like laying eggs or what do you -- spawning or mating or something like that.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `frustrated/neutral` | no, 0/5 seeds |
| emoberta | `excited/neutral` | 3/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to excited
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer frustrated has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, stable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 2.39), Upper lip raiser (intensity: 1.74), Lips part (intensity: 1.66), Jaw drop (intensity: 1.11), Blink (intensity: 0.88), Cheek raiser (intensity: 0.80)*

### IEM-93  ·  gold `angry`  ·  dialogue Ses05F_script03_2, utterance 28

> **WILLIAM:** “Did you see much of Peter Burden after the divorce?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `angry` | yes, 5/5 seeds |
| frozen | `angry` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `angry/neutral` | 4/5 seeds |
| emoberta | `angry/neutral` | 4/5 seeds |
| mlp_only | `angry` | yes, 5/5 seeds |
| proto_only | `angry` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to angry
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with angry, after discarding units that speech itself produces

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Outer brow raiser (intensity: 1.96), Brow lowerer (intensity: 1.67), Dimpler (intensity: 1.10), Upper lip raiser (intensity: 1.07), Lip corner depressor (intensity: 1.07)*

### IEM-94  ·  gold `frustrated`  ·  dialogue Ses05F_impro05, utterance 27

> **ELIZABETH:** “Okay.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated/neutral/sad` | 1/5 seeds |
| generative | `frustrated/neutral` | 3/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `frustrated/neutral` | 4/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to frustrated
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lips part (intensity: 2.02), Jaw drop (intensity: 1.65), Brow lowerer (intensity: 0.92)*

### IEM-95  ·  gold `frustrated`  ·  dialogue Ses05F_impro05, utterance 58

> **ELIZABETH:** “Because they made me check it.  It's too heavy.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `angry/frustrated` | 1/5 seeds |
| emoberta | `angry` | no, 0/5 seeds |
| mlp_only | `angry/frustrated` | 3/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.71), Blink (intensity: 1.16), Lip corner puller (intensity: 0.80)*

### IEM-96  ·  gold `frustrated`  ·  dialogue Ses05F_impro05, utterance 72

> **WILLIAM:** “Well, you can take my stinking fifty dollar voucher and go home and wait and see if your luggage turns up. And if it does, then we'll deliver it to you.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `angry` | no, 0/5 seeds |
| emoberta | `angry/frustrated/neutral` | 3/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the angry/frustrated intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to frustrated than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Dimpler/Lip tightener, conventionally read as consistent with frustrated, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, long turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip corner depressor (intensity: 4.76), Dimpler (intensity: 2.27), Jaw drop (intensity: 2.06), Lip tightener (intensity: 1.51), Chin raiser (intensity: 1.04)*

### IEM-97  ·  gold `frustrated`  ·  dialogue Ses05F_impro05, utterance 74

> **WILLIAM:** “I have no guarantee, absolutely not.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated/neutral` | 2/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | 2/5 seeds |
| emoberta | `frustrated/neutral` | 2/5 seeds |
| mlp_only | `frustrated/neutral` | 4/5 seeds |
| proto_only | `frustrated/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to frustrated

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with low energy, stable voice, rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 4.13), Chin raiser (intensity: 1.41), Lips part (intensity: 1.37), Upper lip raiser (intensity: 0.98)*

### IEM-98  ·  gold `excited`  ·  dialogue Ses05M_impro07, utterance 41

> **WILLIAM:** “Well, I don't know.  I've got to go look for a place.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/neutral` | 3/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `excited/happy` | 2/5 seeds |
| emoberta | `excited/neutral` | 3/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/neutral` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to excited
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with high energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.66), Lips part (intensity: 1.08), Upper lip raiser (intensity: 1.03), Cheek raiser (intensity: 0.86), Lip stretcher (intensity: 0.84)*

### IEM-99  ·  gold `excited`  ·  dialogue Ses05M_impro07, utterance 50

> **WILLIAM:** “I don't care. I don't care.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/neutral` | 4/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `angry/excited/neutral` | 1/5 seeds |
| emoberta | `excited/frustrated` | 4/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to excited
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with high energy, shaky voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.33), Jaw drop (intensity: 1.08), Chin raiser (intensity: 1.02)*

### IEM-100  ·  gold `excited`  ·  dialogue Ses05M_impro07, utterance 54

> **WILLIAM:** “That would be perfect.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `excited/happy` | 3/5 seeds |
| emoberta | `excited` | yes, 5/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to excited
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, stable voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.62), Jaw drop (intensity: 1.51), Cheek raiser (intensity: 1.14), Upper lip raiser (intensity: 1.05), Lips part (intensity: 0.91)*

### IEM-101  ·  gold `excited`  ·  dialogue Ses05M_impro07, utterance 62

> **WILLIAM:** “Loans, scholarships, I've got a lot of scholarships-- Yeah, yeah. I'm- I'm half Native American so I get all those scholarships, too. yeah.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `happy/neutral` | no, 0/5 seeds |
| spcl | `excited/frustrated/neutral` | 2/5 seeds |
| emoberta | `excited/frustrated/neutral` | 3/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/happy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to excited
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Blink (intensity: 2.42), Lip corner puller (intensity: 1.58), Lips part (intensity: 1.28), Upper lip raiser (intensity: 0.81)*

### IEM-102  ·  gold `excited`  ·  dialogue Ses05M_impro07, utterance 75

> **WILLIAM:** “Oh I know, I know.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/neutral` | 4/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `excited` | yes, 5/5 seeds |
| emoberta | `excited` | yes, 5/5 seeds |
| mlp_only | `excited/happy/neutral` | 1/5 seeds |
| proto_only | `happy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, stable voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.12), Cheek raiser (intensity: 1.52), Upper lip raiser (intensity: 1.14), Chin raiser (intensity: 1.08), Lip stretcher (intensity: 1.05), Lips part (intensity: 0.96), Lid tightener (intensity: 0.92)*

### IEM-103  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 0

> **WILLIAM:** “Good God.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/neutral` | 2/5 seeds |
| generative | `excited/neutral` | 1/5 seeds |
| spcl | `excited/sad` | 3/5 seeds |
| emoberta | `excited/frustrated/happy/sad` | 1/5 seeds |
| mlp_only | `excited/neutral` | 4/5 seeds |
| proto_only | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* proto_only fell back to neutral, the majority label, rather than committing to excited
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, rough tone, and minimal background noise.*
- Visual cue: *- Lips part (intensity: 1.85), Chin raiser (intensity: 1.62), Brow lowerer (intensity: 1.18), Dimpler (intensity: 1.13)*

### IEM-104  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 2

> **WILLIAM:** “Hello?  Hello?  What?  Wrong number.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `excited/neutral` | 3/5 seeds |
| emoberta | `excited/happy/neutral` | 2/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to excited
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with low energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Dimpler (intensity: 2.16), Lips part (intensity: 2.06), Jaw drop (intensity: 1.40), Lip corner puller (intensity: 1.22), Outer brow raiser (intensity: 0.94), Brow lowerer (intensity: 0.89), Cheek raiser (intensity: 0.84)*

### IEM-105  ·  gold `excited`  ·  dialogue Ses05F_script03_1, utterance 4

> **ELIZABETH:** “Behave exquisitely.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `excited/happy` | 1/5 seeds |
| emoberta | `happy` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `angry/excited/happy` | 1/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, stable voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.52), Upper lip raiser (intensity: 2.14), Cheek raiser (intensity: 1.76), Lips part (intensity: 1.06), Dimpler (intensity: 1.05), Brow lowerer (intensity: 0.89)*

### IEM-106  ·  gold `frustrated`  ·  dialogue Ses05M_impro04, utterance 55

> **WILLIAM:** “I've tried.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `frustrated` | yes, 5/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `happy/neutral` | no, 0/5 seeds |
| emoberta | `frustrated` | yes, 5/5 seeds |
| mlp_only | `frustrated` | yes, 5/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to frustrated
- *(R4)* the prosody descriptor sits closer to frustrated than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer happy has the opposite valence sign to frustrated, not merely the wrong intensity

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lid raiser (intensity: 0.80)*

### IEM-107  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 1

> **WILLIAM:** “What?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `excited/neutral` | 4/5 seeds |
| spcl | `excited` | yes, 5/5 seeds |
| emoberta | `excited` | yes, 5/5 seeds |
| mlp_only | `excited/neutral` | 4/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to excited
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Dimpler (intensity: 2.05), Jaw drop (intensity: 1.15), Lip corner puller (intensity: 0.85), Blink (intensity: 0.85)*

### IEM-108  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 2

> **WILLIAM:** “Come on, what?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited/neutral` | 1/5 seeds |
| generative | `excited/neutral` | 4/5 seeds |
| spcl | `excited/frustrated` | 4/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer frustrated has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with low energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Dimpler (intensity: 2.44), Jaw drop (intensity: 2.41), Outer brow raiser (intensity: 1.76), Lip corner puller (intensity: 1.25), Inner brow raiser (intensity: 1.16), Lips part (intensity: 1.16), Cheek raiser (intensity: 0.86)*

### IEM-109  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 12

> **ELIZABETH:** “I know me neither.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited` | yes, 5/5 seeds |
| spcl | `happy` | no, 0/5 seeds |
| emoberta | `excited/happy` | 3/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to excited than to happy on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with excited, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 3.40), Cheek raiser (intensity: 2.69), Lip corner puller (intensity: 2.07), Dimpler (intensity: 1.76), Lid tightener (intensity: 1.67), Chin raiser (intensity: 0.82)*

### IEM-110  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 16

> **WILLIAM:** “Well, we always said we'd be in our thirtieth when we got married. And we were going to get married to each other if we didn't by then”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `happy` | no, 0/5 seeds |
| spcl | `excited` | yes, 5/5 seeds |
| emoberta | `excited` | yes, 5/5 seeds |
| mlp_only | `excited` | yes, 5/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Upper lid raiser, conventionally read as consistent with excited, after discarding units that speech itself produces

- Pattern: emotional continuation, long turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lip stretcher (intensity: 2.99), Chin raiser (intensity: 2.44), Inner brow raiser (intensity: 1.37), Nose wrinkler (intensity: 1.01), Upper lid raiser (intensity: 0.81)*

### IEM-111  ·  gold `excited`  ·  dialogue Ses05F_impro03, utterance 40

> **WILLIAM:** “The exact right guy, I fully approve.  He's a wonderful guy.  We have a great time.  He can drink.  That's awesome.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `excited` | yes, 5/5 seeds |
| generative | `excited/happy` | 1/5 seeds |
| spcl | `excited` | yes, 5/5 seeds |
| emoberta | `happy` | no, 0/5 seeds |
| mlp_only | `excited/happy` | 3/5 seeds |
| proto_only | `excited/happy` | 4/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the excited/happy intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 3.12), Dimpler (intensity: 2.08), Lips part (intensity: 1.83), Outer brow raiser (intensity: 1.42)*

### IEM-112  ·  gold `excited`  ·  dialogue Ses05F_script02_1, utterance 25

> **WILLIAM:** “Think about people in Kansas, they have to get a- a plane reservation and a hotel reservation just to see this uh- but we are just forty minutes away.  Too good to pass up.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `excited` | yes, 5/5 seeds |
| frozen | `frustrated/neutral` | no, 0/5 seeds |
| generative | `excited/neutral` | 4/5 seeds |
| spcl | `excited/frustrated` | 4/5 seeds |
| emoberta | `excited` | yes, 5/5 seeds |
| mlp_only | `excited/frustrated` | 4/5 seeds |
| proto_only | `excited` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to excited
- *(R4)* the prosody descriptor sits closer to excited than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R8)* the comparator answer frustrated has the opposite valence sign to excited, not merely the wrong intensity

- Pattern: emotional continuation, long turn, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- No visual expressions detected.*

### IEM-113  ·  gold `frustrated`  ·  dialogue Ses05F_script02_1, utterance 36

> **ELIZABETH:** “We didn't see them the first time either.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `frustrated` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `frustrated` | yes, 5/5 seeds |
| spcl | `frustrated/neutral` | 4/5 seeds |
| emoberta | `frustrated/neutral` | 4/5 seeds |
| mlp_only | `frustrated/neutral` | 4/5 seeds |
| proto_only | `frustrated` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to frustrated
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.39), Jaw drop (intensity: 1.09)*

### IEM-114  ·  gold `neutral`  ·  dialogue Ses05F_script01_3, utterance 5

> **WILLIAM:** “What?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `excited` | no, 0/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to excited on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- low-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 1.93), Lip corner depressor (intensity: 1.25), Brow lowerer (intensity: 0.95)*

### IEM-115  ·  gold `neutral`  ·  dialogue Ses05M_impro04, utterance 21

> **ELIZABETH:** “L.A. is really hard.  I mean, have you tried like just going into a bar a couple of times to make friends with people who work there? and”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, long turn, neutral gold
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, slightly unstable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lip stretcher (intensity: 1.79), Dimpler (intensity: 1.71), Jaw drop (intensity: 1.46), Brow lowerer (intensity: 1.24), Lip corner depressor (intensity: 1.16), Cheek raiser (intensity: 0.95)*

### IEM-116  ·  gold `neutral`  ·  dialogue Ses05M_script01_1, utterance 30

> **ELIZABETH:** “Have you asked Annie yet?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated/neutral` | 2/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, neutral gold
- Audio cue: *- high-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lip corner depressor (intensity: 4.41), Dimpler (intensity: 2.17), Upper lip raiser (intensity: 1.73), Brow lowerer (intensity: 1.53), Chin raiser (intensity: 1.46), Jaw drop (intensity: 1.41), Lid tightener (intensity: 0.83)*

### IEM-117  ·  gold `neutral`  ·  dialogue Ses05M_script02_2, utterance 6

> **WILLIAM:** “uh, Carla Can I ask you a question?  no, don't get upset, but are you having your period?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `frustrated` | no, 0/5 seeds |
| spcl | `frustrated/neutral` | 4/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R0)* ProCL recovers neutral on every seed where the comparators do not; no single lexical, prosodic or facial rule accounts for it

- Pattern: emotional shift, neutral gold
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 1.20), Cheek raiser (intensity: 1.11), Lip corner puller (intensity: 0.93), Lip stretcher (intensity: 0.90)*

### IEM-118  ·  gold `neutral`  ·  dialogue Ses05M_script03_1, utterance 17

> **ELIZABETH:** “Who's they?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `frustrated/neutral` | 4/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `excited/happy/neutral` | 2/5 seeds |
| emoberta | `excited` | no, 0/5 seeds |
| mlp_only | `happy/neutral` | 3/5 seeds |
| proto_only | `neutral/sad` | 3/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- high-pitched, stable speech with low energy, shaky voice, clear tone, and minimal background noise.*
- Visual cue: *- Outer brow raiser (intensity: 2.56), Lip stretcher (intensity: 2.28), Brow lowerer (intensity: 1.49), Inner brow raiser (intensity: 0.86), Chin raiser (intensity: 0.85)*

### IEM-119  ·  gold `neutral`  ·  dialogue Ses05F_script03_2, utterance 11

> **WILLIAM:** “So am I, bored stiff.  Would you like some brandy?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `angry/frustrated/neutral` | 2/5 seeds |
| emoberta | `angry/frustrated/neutral` | 2/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `frustrated` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional shift, neutral gold
- Audio cue: *- low-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Brow lowerer (intensity: 1.57), Jaw drop (intensity: 1.35), Lips part (intensity: 1.30), Lip corner depressor (intensity: 1.23), Chin raiser (intensity: 0.93)*

### IEM-120  ·  gold `neutral`  ·  dialogue Ses05F_script01_1, utterance 34

> **ELIZABETH:** “Have you asked Annie yet to marry you?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, neutral gold
- Audio cue: *- high-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lip corner depressor (intensity: 1.63), Lip tightener (intensity: 0.86), Lip stretcher (intensity: 0.84), Jaw drop (intensity: 0.83)*

### IEM-121  ·  gold `neutral`  ·  dialogue Ses05F_impro05, utterance 85

> **WILLIAM:** “And while I really would love to be able to hand you your bag right now, obviously I can't do that.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `frustrated` | no, 0/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `frustrated/neutral` | 3/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `frustrated/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, neutral gold
- Audio cue: *- low-pitched, moderately expressive speech with moderate energy, stable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Dimpler (intensity: 1.57), Outer brow raiser (intensity: 1.47), Brow lowerer (intensity: 1.38), Lip corner depressor (intensity: 1.35), Upper lip raiser (intensity: 1.24), Chin raiser (intensity: 0.87)*

### IEM-122  ·  gold `neutral`  ·  dialogue Ses05M_impro04, utterance 6

> **ELIZABETH:** “What have you been trying?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `sad` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional shift, neutral gold
- Audio cue: *- high-pitched, stable speech with low energy, slightly unstable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 1.83), Upper lip raiser (intensity: 1.30), Brow lowerer (intensity: 1.29), Lid tightener (intensity: 1.07), Chin raiser (intensity: 1.00), Lips part (intensity: 0.88), Dimpler (intensity: 0.83)*

### IEM-123  ·  gold `neutral`  ·  dialogue Ses05M_impro05, utterance 27

> **ELIZABETH:** “Um, well, there's not much I can do.  I can, you can file this report and we'll call you when it comes in.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `frustrated` | no, 0/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `frustrated/neutral` | 3/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, neutral gold
- Audio cue: *- moderate-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 1.23), Brow lowerer (intensity: 1.19), Dimpler (intensity: 1.07), Upper lip raiser (intensity: 1.01), Lip corner depressor (intensity: 0.95), Lid tightener (intensity: 0.94), Jaw drop (intensity: 0.94)*

### IEM-124  ·  gold `neutral`  ·  dialogue Ses05F_script02_1, utterance 12

> **ELIZABETH:** “yes.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |
| mlp_only | `neutral/sad` | 4/5 seeds |
| proto_only | `frustrated/sad` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- moderate-pitched, stable speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 1.24), Lips part (intensity: 1.07), Brow lowerer (intensity: 1.02)*

### IEM-125  ·  gold `neutral`  ·  dialogue Ses05F_script02_2, utterance 3

> **WILLIAM:** “I am not the only one, look at all these people.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `frustrated` | no, 0/5 seeds |
| generative | `frustrated/neutral` | 4/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `frustrated/neutral` | 3/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- No visual expressions detected.*

### IEM-126  ·  gold `neutral`  ·  dialogue Ses05M_script01_1, utterance 32

> **ELIZABETH:** “Well, the trouble is you never saw enough women.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `angry/frustrated` | no, 0/5 seeds |
| emoberta | `frustrated/sad` | no, 0/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- moderate-pitched, moderately expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 4.34), Lips part (intensity: 1.55), Chin raiser (intensity: 1.49), Brow lowerer (intensity: 1.45), Lid tightener (intensity: 1.09), Dimpler (intensity: 0.99), Lip corner puller (intensity: 0.90), Cheek raiser (intensity: 0.80)*

### IEM-127  ·  gold `neutral`  ·  dialogue Ses05F_impro08, utterance 38

> **WILLIAM:** “Are you taking the late fee off of my account then?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `angry/frustrated` | no, 0/5 seeds |
| emoberta | `angry/frustrated` | no, 0/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to angry on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- low-pitched, moderately expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 4.30), Lips part (intensity: 2.08), Chin raiser (intensity: 1.31), Brow lowerer (intensity: 0.89)*

### IEM-128  ·  gold `neutral`  ·  dialogue Ses05M_impro08, utterance 17

> **ELIZABETH:** “yeah.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral/sad` | 4/5 seeds |
| emoberta | `frustrated` | no, 0/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to frustrated on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, neutral gold
- Audio cue: *- low-pitched, moderately expressive speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 3.49), Lips part (intensity: 1.85), Chin raiser (intensity: 1.79), Dimpler (intensity: 1.07)*

### IEM-129  ·  gold `neutral`  ·  dialogue Ses05M_script01_3, utterance 5

> **ELIZABETH:** “I figured they would, your mother at least.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral/sad` | 3/5 seeds |
| emoberta | `happy/neutral/sad` | 2/5 seeds |
| mlp_only | `happy/neutral/sad` | 1/5 seeds |
| proto_only | `happy/sad` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R7)* the prototype branch alone (&alpha;=0) fails, so the gated fusion of the two branches is what recovers it

- Pattern: emotional continuation, neutral gold
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 2.70), Lips part (intensity: 2.06), Lip corner puller (intensity: 1.30), Dimpler (intensity: 1.13), Lid tightener (intensity: 1.12), Brow lowerer (intensity: 1.10), Cheek raiser (intensity: 1.07), Upper lip raiser (intensity: 0.92)*

### IEM-130  ·  gold `neutral`  ·  dialogue Ses05F_impro05, utterance 8

> **ELIZABETH:** “Right.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `angry/frustrated` | no, 0/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `frustrated/neutral` | 4/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R0)* ProCL recovers neutral on every seed where the comparators do not; no single lexical, prosodic or facial rule accounts for it

- Pattern: emotional continuation, short generic turn, neutral gold
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.08), Jaw drop (intensity: 1.67), Lip corner puller (intensity: 0.98)*

### IEM-131  ·  gold `neutral`  ·  dialogue Ses05M_impro05, utterance 8

> **WILLIAM:** “I was coming from um the Midwest, like Iowa.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `frustrated` | no, 0/5 seeds |
| emoberta | `frustrated/neutral` | 1/5 seeds |
| mlp_only | `neutral` | yes, 5/5 seeds |
| proto_only | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, clear tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 1.79), Upper lip raiser (intensity: 1.76), Jaw drop (intensity: 0.86)*

## MELD (150 examples)

### MEL-1  ·  gold `sadness`  ·  dialogue 1320, utterance 0

> **Phoebe:** “Okay, umm, it's this tragic love story between Cathy and Heathcliff and umm, it takes place on like these really creepy mores in England.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically positive while the gold label is sadness; the comparators answered neutral, i.e. they took the words at face value, whereas ProCL did not
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: affect-incongruent (sarcasm-like), confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with moderate energy, slightly unstable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lid tightener (intensity: 2.40), Blink (intensity: 1.70), Lips part (intensity: 1.67), Lip corner puller (intensity: 1.59), Upper lip raiser (intensity: 1.38)*

### MEL-2  ·  gold `anger`  ·  dialogue 1255, utterance 4

> **Rachel:** “Ohh, well, this is just perfect!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger/joy` | 4/5 seeds |
| generative | `joy` | no, 0/5 seeds |
| spcl | `joy` | no, 0/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically positive while the gold label is anger; the comparators answered joy, i.e. they took the words at face value, whereas ProCL did not
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to anger, not merely the wrong intensity

- Pattern: affect-incongruent (sarcasm-like), emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 3.38), Dimpler (intensity: 2.29), Brow lowerer (intensity: 2.01), Inner brow raiser (intensity: 1.08), Outer brow raiser (intensity: 0.99), Lip stretcher (intensity: 0.93)*

### MEL-3  ·  gold `anger`  ·  dialogue 1273, utterance 16

> **Chandler:** “I dont have anything against the beautiful guest room, especially since everybody we know lives about 30 seconds away!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger/neutral` | 1/5 seeds |
| spcl | `joy/neutral` | no, 0/5 seeds |
| emoberta | `joy/neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically positive while the gold label is anger; the comparators answered joy/neutral, i.e. they took the words at face value, whereas ProCL did not
- *(R2)* frozen/spcl/emoberta fell back to neutral, the majority label, rather than committing to anger
- *(R5)* the visual block contains Lid tightener/Brow lowerer, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to anger, not merely the wrong intensity

- Pattern: affect-incongruent (sarcasm-like), emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Inner brow raiser (intensity: 3.27), Jaw drop (intensity: 2.68), Lips part (intensity: 2.02), Chin raiser (intensity: 1.50), Lid tightener (intensity: 0.99), Outer brow raiser (intensity: 0.94), Brow lowerer (intensity: 0.80)*

### MEL-4  ·  gold `sadness`  ·  dialogue 1277, utterance 5

> **Chandler:** “Okay, good-bye. Good-bye.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/sadness` | 1/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `joy/neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically positive while the gold label is sadness; the comparators answered joy/neutral, i.e. they took the words at face value, whereas ProCL did not
- *(R2)* frozen/spcl/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to sadness, not merely the wrong intensity

- Pattern: affect-incongruent (sarcasm-like), emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 3.12), Lips part (intensity: 2.64), Lid tightener (intensity: 2.35), Cheek raiser (intensity: 1.97), Dimpler (intensity: 1.88), Jaw drop (intensity: 1.55), Lip corner puller (intensity: 1.31), Brow lowerer (intensity: 0.94)*

### MEL-5  ·  gold `anger`  ·  dialogue 1162, utterance 13

> **Rachel:** “Fine! Im sorry for your loss!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `sadness` | no, 0/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `anger/sadness` | 2/5 seeds |
| emoberta | `anger/sadness` | 2/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically positive while the gold label is anger; the comparators answered sadness, i.e. they took the words at face value, whereas ProCL did not
- *(R5)* the visual block contains Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: affect-incongruent (sarcasm-like), emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.86), Lid tightener (intensity: 1.60), Dimpler (intensity: 1.18), Lip corner puller (intensity: 0.94), Cheek raiser (intensity: 0.91)*

### MEL-6  ·  gold `anger`  ·  dialogue 1273, utterance 15

> **Monica:** “What do you have against the beautiful guest room?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `anger/disgust` | 4/5 seeds |
| emoberta | `anger/neutral/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R1)* the wording is lexically positive while the gold label is anger; the comparators answered neutral, i.e. they took the words at face value, whereas ProCL did not
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to anger
- *(R4)* the prosody descriptor sits closer to anger than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip tightener/Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: affect-incongruent (sarcasm-like), emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip tightener (intensity: 2.80), Chin raiser (intensity: 2.24), Lip corner depressor (intensity: 1.84), Lip corner puller (intensity: 1.69), Inner brow raiser (intensity: 1.66), Lid tightener (intensity: 1.36), Jaw drop (intensity: 1.05), Cheek raiser (intensity: 0.96), Dimpler (intensity: 0.86)*

### MEL-7  ·  gold `fear`  ·  dialogue 1157, utterance 5

> **Joey:** “Oh my God! I overslept! I was supposed to be on the set a half an hour ago! I gotta get out of here!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `fear` | yes, 5/5 seeds |
| frozen | `anger/surprise` | no, 0/5 seeds |
| generative | `surprise` | no, 0/5 seeds |
| spcl | `anger/surprise` | no, 0/5 seeds |
| emoberta | `anger/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Inner brow raiser, conventionally read as consistent with fear, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- high-pitched, moderately expressive speech with high energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.90), Dimpler (intensity: 2.31), Lid tightener (intensity: 2.30), Cheek raiser (intensity: 2.18), Upper lip raiser (intensity: 2.15), Brow lowerer (intensity: 2.07), Inner brow raiser (intensity: 1.11)*

### MEL-8  ·  gold `disgust`  ·  dialogue 1276, utterance 13

> **Phoebe:** “Are you kidding?! Another week with that sip, Ill kill”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `anger` | no, 0/5 seeds |
| generative | `anger` | no, 0/5 seeds |
| spcl | `anger` | no, 0/5 seeds |
| emoberta | `anger` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the anger/disgust intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with disgust, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- high-pitched, moderately expressive speech with high energy, slightly unstable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 2.07), Jaw drop (intensity: 1.84), Brow lowerer (intensity: 1.56), Lips part (intensity: 1.20)*

### MEL-9  ·  gold `disgust`  ·  dialogue 1170, utterance 12

> **Ross:** “Four percent. Okay. I tip more than that when theres a bug in my food.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `disgust/neutral` | 1/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/emoberta fell back to neutral, the majority label, rather than committing to disgust
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- low-pitched, moderately expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip corner depressor (intensity: 5.00), Chin raiser (intensity: 5.00), Lip stretcher (intensity: 4.03), Lips part (intensity: 3.74), Upper lip raiser (intensity: 2.71)*

### MEL-10  ·  gold `disgust`  ·  dialogue 1214, utterance 1

> **Monica:** “Look, not that I enjoy talking about people who I went to high school with, cause I do, but umm, maybe we could talk about something else?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `disgust/neutral` | 1/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/emoberta fell back to neutral, the majority label, rather than committing to disgust
- *(R4)* the prosody descriptor sits closer to disgust than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer/Nose wrinkler, conventionally read as consistent with disgust, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, long turn, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.52), Upper lip raiser (intensity: 1.86), Chin raiser (intensity: 1.81), Lips part (intensity: 1.67), Lip stretcher (intensity: 1.55), Lip corner puller (intensity: 1.32), Brow lowerer (intensity: 1.09), Nose wrinkler (intensity: 0.83)*

### MEL-11  ·  gold `fear`  ·  dialogue 1258, utterance 1

> **Phoebe:** “No! No!! Its me! Its me! I-I didnt want to make any noise!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `fear` | yes, 5/5 seeds |
| frozen | `anger/fear/neutral` | 3/5 seeds |
| generative | `fear` | yes, 5/5 seeds |
| spcl | `surprise` | no, 0/5 seeds |
| emoberta | `anger/joy/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to fear than to anger/surprise on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to fear, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- high-pitched, stable speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Brow lowerer (intensity: 3.04), Jaw drop (intensity: 2.71), Chin raiser (intensity: 2.10), Lips part (intensity: 1.77), Dimpler (intensity: 1.47), Upper lip raiser (intensity: 1.11)*

### MEL-12  ·  gold `fear`  ·  dialogue 1286, utterance 15

> **Ross:** “I cant-I cant stay here all night, and if I go in there shes-shes gonna wanna... do stuff.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `fear` | yes, 5/5 seeds |
| frozen | `fear/neutral/sadness` | 1/5 seeds |
| generative | `fear/neutral` | 4/5 seeds |
| spcl | `sadness` | no, 0/5 seeds |
| emoberta | `neutral/sadness` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to fear
- *(R3)* the comparator error stays inside the fear/sadness intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Lip corner depressor (intensity: 2.46), Dimpler (intensity: 1.96), Chin raiser (intensity: 1.57)*

### MEL-13  ·  gold `disgust`  ·  dialogue 1170, utterance 14

> **Ross:** “Yeah, Im gonna go to a doctor who went to school in a mini-mall.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `disgust` | yes, 5/5 seeds |
| spcl | `disgust` | yes, 5/5 seeds |
| emoberta | `disgust/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to disgust
- *(R4)* the prosody descriptor sits closer to disgust than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer/Nose wrinkler/Dimpler, conventionally read as consistent with disgust, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 3.35), Upper lip raiser (intensity: 1.98), Brow lowerer (intensity: 1.90), Nose wrinkler (intensity: 1.89), Dimpler (intensity: 1.55), Blink (intensity: 1.44), Lid tightener (intensity: 1.30), Lip tightener (intensity: 1.25)*

### MEL-14  ·  gold `disgust`  ·  dialogue 1218, utterance 3

> **Joey:** “No way are you cool enough to pull of Clint.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `disgust` | yes, 5/5 seeds |
| spcl | `disgust/neutral` | 4/5 seeds |
| emoberta | `disgust/joy/neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to disgust
- *(R4)* the prosody descriptor sits closer to disgust than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Dimpler, conventionally read as consistent with disgust, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Outer brow raiser (intensity: 2.01), Dimpler (intensity: 1.76), Jaw drop (intensity: 1.53), Lip corner puller (intensity: 1.37), Lip corner depressor (intensity: 1.33), Lip tightener (intensity: 1.03), Blink (intensity: 1.03), Upper lip raiser (intensity: 0.82)*

### MEL-15  ·  gold `disgust`  ·  dialogue 1223, utterance 9

> **Ross:** “What do you think you're gonna do, have sex with her right here    on my couch?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `anger/disgust` | 4/5 seeds |
| generative | `disgust/surprise` | 4/5 seeds |
| spcl | `anger/disgust` | 4/5 seeds |
| emoberta | `anger` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the anger/disgust intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to disgust than to anger on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with disgust, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- moderate-pitched, stable speech with low energy, shaky voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Brow lowerer (intensity: 1.47), Lip corner puller (intensity: 1.34), Chin raiser (intensity: 1.15), Cheek raiser (intensity: 1.01), Upper lip raiser (intensity: 0.95), Jaw drop (intensity: 0.88)*

### MEL-16  ·  gold `disgust`  ·  dialogue 1239, utterance 5

> **Ross:** “It tastes like feet!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `disgust` | yes, 5/5 seeds |
| generative | `disgust` | yes, 5/5 seeds |
| spcl | `joy/surprise` | no, 0/5 seeds |
| emoberta | `disgust/joy/surprise` | 2/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Dimpler/Nose wrinkler, conventionally read as consistent with disgust, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to disgust, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- high-pitched, moderately expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 5.00), Jaw drop (intensity: 4.24), Lip corner depressor (intensity: 3.61), Dimpler (intensity: 2.79), Chin raiser (intensity: 1.90), Lip corner puller (intensity: 1.25), Lip tightener (intensity: 1.14), Upper lip raiser (intensity: 1.10), Nose wrinkler (intensity: 1.03), Inne*

### MEL-17  ·  gold `disgust`  ·  dialogue 1276, utterance 2

> **Monica:** “No! No-no! He is totally incompetent. I called the chef who recommended him to me. He said, "Ha-ha! Gotcha!"”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `disgust` | yes, 5/5 seeds |
| frozen | `anger` | no, 0/5 seeds |
| spcl | `anger/disgust` | 1/5 seeds |
| emoberta | `anger/disgust` | 2/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the anger/disgust intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair, rare class
- Audio cue: *- high-pitched, stable speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 3.36), Chin raiser (intensity: 2.25), Inner brow raiser (intensity: 0.87)*

### MEL-18  ·  gold `fear`  ·  dialogue 1335, utterance 4

> **Phoebe:** “Help!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `fear` | yes, 5/5 seeds |
| frozen | `fear/sadness` | 4/5 seeds |
| generative | `fear` | yes, 5/5 seeds |
| spcl | `anger/fear` | 1/5 seeds |
| emoberta | `anger/sadness/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the fear/sadness intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to fear than to sadness on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair, rare class
- Audio cue: *- high-pitched, stable speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 4.24), Lips part (intensity: 2.47), Jaw drop (intensity: 2.39), Lip tightener (intensity: 2.32), Chin raiser (intensity: 2.04), Lid tightener (intensity: 1.15), Upper lip raiser (intensity: 0.93), Dimpler (intensity: 0.89)*

### MEL-19  ·  gold `surprise`  ·  dialogue 1211, utterance 8

> **Chandler:** “Right!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | no, 0/5 seeds |
| spcl | `joy` | no, 0/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 2.61), Cheek raiser (intensity: 2.50), Dimpler (intensity: 2.48), Lid tightener (intensity: 2.11), Lip corner puller (intensity: 1.51), Upper lip raiser (intensity: 1.11)*

### MEL-20  ·  gold `joy`  ·  dialogue 1248, utterance 7

> **Phoebe:** “This way I'm just y'know, the exotic, generous stranger.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lip tightener (intensity: 3.03), Chin raiser (intensity: 2.59), Lip corner depressor (intensity: 2.19), Lip corner puller (intensity: 1.06), Blink (intensity: 0.99), Dimpler (intensity: 0.93)*

### MEL-21  ·  gold `joy`  ·  dialogue 1267, utterance 5

> **Joey:** “Thursdays clearly not good for ya, pick a day!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger/neutral` | no, 0/5 seeds |
| spcl | `anger/neutral` | no, 0/5 seeds |
| emoberta | `anger/disgust/neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to anger/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer anger/disgust has the opposite valence sign to joy, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Outer brow raiser (intensity: 1.38), Chin raiser (intensity: 1.31), Lip stretcher (intensity: 1.00), Dimpler (intensity: 0.95), Jaw drop (intensity: 0.95), Lid tightener (intensity: 0.90)*

### MEL-22  ·  gold `sadness`  ·  dialogue 1308, utterance 8

> **Rachel:** “No. A break from us.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `anger` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `anger` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to anger/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner depressor, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, shaky voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lip corner depressor (intensity: 3.45), Lip stretcher (intensity: 2.54), Lips part (intensity: 1.98), Upper lip raiser (intensity: 1.97), Lid tightener (intensity: 1.93), Chin raiser (intensity: 1.62), Cheek raiser (intensity: 0.82)*

### MEL-23  ·  gold `joy`  ·  dialogue 1411, utterance 9

> **Joey:** “Joe Stalin. Y'know, that's pretty good.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/spcl/emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip tightener (intensity: 3.03), Dimpler (intensity: 2.97), Jaw drop (intensity: 2.32), Chin raiser (intensity: 1.84), Inner brow raiser (intensity: 1.76), Brow lowerer (intensity: 0.94), Lid tightener (intensity: 0.88)*

### MEL-24  ·  gold `joy`  ·  dialogue 1182, utterance 7

> **Ross:** “No, but I want...I want the pinecones!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger/sadness` | no, 0/5 seeds |
| spcl | `anger/fear/sadness` | no, 0/5 seeds |
| emoberta | `anger/joy/sadness` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to anger/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer anger/fear/sadness has the opposite valence sign to joy, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with low energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Lid tightener (intensity: 3.27), Cheek raiser (intensity: 1.75), Lips part (intensity: 1.73), Upper lip raiser (intensity: 1.63), Nose wrinkler (intensity: 1.61), Dimpler (intensity: 1.51), Lip corner puller (intensity: 1.46), Blink (intensity: 0.96)*

### MEL-25  ·  gold `anger`  ·  dialogue 1205, utterance 10

> **Ross:** “Ezel!  Hey Gunther! Youre an ezel!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger` | yes, 5/5 seeds |
| generative | `joy` | no, 0/5 seeds |
| spcl | `joy` | no, 0/5 seeds |
| emoberta | `joy/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to anger, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, clear tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 2.37), Lip corner depressor (intensity: 2.17), Lips part (intensity: 1.20), Upper lip raiser (intensity: 1.18), Lip corner puller (intensity: 0.91)*

### MEL-26  ·  gold `joy`  ·  dialogue 1210, utterance 1

> **Chandler:** “We were playing Gin? Y'know if we were a couple, we could play this game naked.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `joy/neutral` | 2/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 3.21), Lip corner puller (intensity: 2.58), Upper lip raiser (intensity: 2.40), Cheek raiser (intensity: 2.00), Dimpler (intensity: 1.51), Jaw drop (intensity: 1.44), Blink (intensity: 1.00), Inner brow raiser (intensity: 0.90)*

### MEL-27  ·  gold `sadness`  ·  dialogue 1277, utterance 1

> **Chandler:** “Well, I-I guess I gotta go.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `sadness` | yes, 5/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/spcl/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.51), Brow lowerer (intensity: 1.42)*

### MEL-28  ·  gold `anger`  ·  dialogue 1328, utterance 16

> **Rachel:** “Yknow what Tag, if we went down to the office you would see those contracts sitting on your desk.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger/neutral` | 4/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/spcl/emoberta fell back to neutral, the majority label, rather than committing to anger
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with low energy, slightly unstable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 3.66), Inner brow raiser (intensity: 1.86), Lip stretcher (intensity: 1.70), Lips part (intensity: 1.41), Brow lowerer (intensity: 1.16), Chin raiser (intensity: 1.11), Blink (intensity: 0.89)*

### MEL-29  ·  gold `surprise`  ·  dialogue 1381, utterance 12

> **Chandler:** “Does this mean were gonna have to start paying for coffee?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | 1/5 seeds |
| generative | `neutral/sadness` | no, 0/5 seeds |
| spcl | `sadness` | no, 0/5 seeds |
| emoberta | `sadness` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.51), Lid tightener (intensity: 1.93), Lips part (intensity: 1.65), Brow lowerer (intensity: 1.39), Chin raiser (intensity: 1.16), Lip corner depressor (intensity: 1.04), Lip corner puller (intensity: 0.99), Jaw drop (intensity: 0.89)*

### MEL-30  ·  gold `sadness`  ·  dialogue 1405, utterance 10

> **Ross:** “Yeah, I know.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral/sadness` | 1/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R5)* the visual block contains Lip corner depressor, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 1.19), Dimpler (intensity: 1.12), Lip corner depressor (intensity: 0.90), Outer brow raiser (intensity: 0.82)*

### MEL-31  ·  gold `sadness`  ·  dialogue 1405, utterance 11

> **Ross:** “I mean, no, youre right.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral/sadness` | 3/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, shaky voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 4.29), Jaw drop (intensity: 4.07), Brow lowerer (intensity: 1.17)*

### MEL-32  ·  gold `surprise`  ·  dialogue 1160, utterance 4

> **Monica:** “So you can like, bite, and pull peoples hair and stuff?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 3.57), Jaw drop (intensity: 2.25), Upper lip raiser (intensity: 1.73), Lip corner depressor (intensity: 1.64), Dimpler (intensity: 1.60), Inner brow raiser (intensity: 1.02)*

### MEL-33  ·  gold `joy`  ·  dialogue 1167, utterance 1

> **Joey:** “Yeah!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy/surprise` | 4/5 seeds |
| emoberta | `neutral/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to joy than to neutral/surprise on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.93), Lid tightener (intensity: 1.84), Lips part (intensity: 1.08), Brow lowerer (intensity: 0.98)*

### MEL-34  ·  gold `joy`  ·  dialogue 1168, utterance 2

> **Phoebe:** “Okay!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 4/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, stable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 4.54), Lips part (intensity: 2.40), Cheek raiser (intensity: 1.77), Lip stretcher (intensity: 1.65), Chin raiser (intensity: 1.13), Lid tightener (intensity: 1.03), Jaw drop (intensity: 1.00)*

### MEL-35  ·  gold `sadness`  ·  dialogue 1175, utterance 6

> **Chandler:** “Well, y'know, you and me, it had to end sometime.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `sadness` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral/sadness` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer/Inner brow raiser, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Lips part (intensity: 3.60), Jaw drop (intensity: 3.05), Brow lowerer (intensity: 2.08), Lid tightener (intensity: 1.70), Upper lip raiser (intensity: 1.13), Inner brow raiser (intensity: 1.05), Cheek raiser (intensity: 0.81)*

### MEL-36  ·  gold `surprise`  ·  dialogue 1194, utterance 3

> **Phoebe:** “Who, Josh?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | 2/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with low energy, shaky voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 2.86), Jaw drop (intensity: 2.78), Lips part (intensity: 1.38), Blink (intensity: 1.22), Brow lowerer (intensity: 0.97), Upper lip raiser (intensity: 0.93)*

### MEL-37  ·  gold `surprise`  ·  dialogue 1195, utterance 7

> **Monica:** “Okay, so you were trying to play bad this whole time.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | 2/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `anger/neutral` | no, 0/5 seeds |
| emoberta | `anger/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/spcl fell back to neutral, the majority label, rather than committing to surprise
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 2.98), Lid tightener (intensity: 2.23), Upper lip raiser (intensity: 1.33), Lip corner puller (intensity: 1.22), Cheek raiser (intensity: 1.14), Dimpler (intensity: 1.05)*

### MEL-38  ·  gold `joy`  ·  dialogue 1202, utterance 11

> **Chandler:** “Y'know we'd have no interruptions and we could be naked the entire time.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 1/5 seeds |
| spcl | `joy/neutral` | 2/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with low energy, slightly unstable voice, clear tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 1.99), Lips part (intensity: 1.71), Jaw drop (intensity: 1.52), Brow lowerer (intensity: 1.42), Inner brow raiser (intensity: 1.41), Lid tightener (intensity: 1.28), Dimpler (intensity: 0.94), Upper lip raiser (intensity: 0.88), Lip tightener (intensity: 0.83)*

### MEL-39  ·  gold `anger`  ·  dialogue 1218, utterance 9

> **Chandler:** “Its Clint!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger` | yes, 5/5 seeds |
| generative | `anger/joy` | 3/5 seeds |
| spcl | `joy` | no, 0/5 seeds |
| emoberta | `joy/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Brow lowerer/Lip tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to anger, not merely the wrong intensity

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Brow lowerer (intensity: 2.03), Lip tightener (intensity: 1.56), Dimpler (intensity: 1.12), Lip corner puller (intensity: 0.89), Upper lip raiser (intensity: 0.86)*

### MEL-40  ·  gold `joy`  ·  dialogue 1248, utterance 12

> **Phoebe:** “If anything I'm making you look better!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger/joy/neutral` | 2/5 seeds |
| spcl | `anger` | no, 0/5 seeds |
| emoberta | `anger/joy/neutral` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to anger on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer anger has the opposite valence sign to joy, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 2.92), Lips part (intensity: 2.08), Lip corner depressor (intensity: 2.01), Lip stretcher (intensity: 1.62), Lip corner puller (intensity: 1.06), Upper lip raiser (intensity: 0.87)*

### MEL-41  ·  gold `surprise`  ·  dialogue 1251, utterance 0

> **Rachel:** “Wow, this is so cool, you guys. The entire city is blacked out!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `surprise` | yes, 5/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `joy` | no, 0/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Upper lid raiser, conventionally read as consistent with surprise, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with moderate energy, stable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 3.13), Jaw drop (intensity: 2.52), Upper lid raiser (intensity: 1.73), Upper lip raiser (intensity: 1.64), Lips part (intensity: 1.62), Inner brow raiser (intensity: 1.52), Lip stretcher (intensity: 1.38), Brow lowerer (intensity: 1.37), Lip corner depressor (intensity: 1.2*

### MEL-42  ·  gold `anger`  ·  dialogue 1297, utterance 6

> **Monica:** “Am I doing here? Why? Surprised to see me? Ross brought me. How do you like that?!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger` | yes, 5/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `surprise` | no, 0/5 seeds |
| emoberta | `surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Inner brow raiser (intensity: 3.01), Outer brow raiser (intensity: 2.07), Lips part (intensity: 1.18), Brow lowerer (intensity: 0.97), Jaw drop (intensity: 0.82)*

### MEL-43  ·  gold `sadness`  ·  dialogue 1302, utterance 0

> **Chandler:** “Ohhh. Dont go.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `fear/sadness` | 1/5 seeds |
| generative | `fear/sadness` | 3/5 seeds |
| spcl | `fear` | no, 0/5 seeds |
| emoberta | `fear` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the fear/sadness intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R5)* the visual block contains Lip corner depressor/Inner brow raiser, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 4.03), Chin raiser (intensity: 2.62), Upper lip raiser (intensity: 2.41), Lid tightener (intensity: 2.36), Jaw drop (intensity: 2.16), Lip stretcher (intensity: 2.02), Lips part (intensity: 1.96), Lip tightener (intensity: 1.75), Inner brow raiser (intensity: 1.66)*

### MEL-44  ·  gold `sadness`  ·  dialogue 1313, utterance 6

> **Monica:** “Dont I deserve a few tears?!!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `anger/sadness` | 3/5 seeds |
| generative | `anger/sadness` | 1/5 seeds |
| spcl | `anger` | no, 0/5 seeds |
| emoberta | `anger` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Lip corner depressor/Inner brow raiser, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with moderate energy, slightly unstable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Blink (intensity: 2.18), Dimpler (intensity: 2.16), Lip corner depressor (intensity: 1.72), Inner brow raiser (intensity: 1.08), Nose wrinkler (intensity: 0.98)*

### MEL-45  ·  gold `anger`  ·  dialogue 1320, utterance 14

> **The Teacher:** “Are you just repeating what I'm saying?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `anger/neutral` | 3/5 seeds |
| emoberta | `anger/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative fell back to neutral, the majority label, rather than committing to anger
- *(R5)* the visual block contains Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 3.15), Lip corner depressor (intensity: 2.45), Lips part (intensity: 2.21), Upper lip raiser (intensity: 2.12), Lid tightener (intensity: 1.57), Lip stretcher (intensity: 1.52), Inner brow raiser (intensity: 0.88)*

### MEL-46  ·  gold `anger`  ·  dialogue 1321, utterance 17

> **The Stripper:** “I make $1,600 a week doing what I do; any of you guys make that?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger` | yes, 5/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl/emoberta fell back to neutral, the majority label, rather than committing to anger
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lips part (intensity: 2.36), Jaw drop (intensity: 2.25), Brow lowerer (intensity: 2.01), Chin raiser (intensity: 1.74), Lip corner depressor (intensity: 0.95)*

### MEL-47  ·  gold `surprise`  ·  dialogue 1326, utterance 1

> **Monica:** “No!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `anger/surprise` | 1/5 seeds |
| generative | `anger/joy` | no, 0/5 seeds |
| spcl | `anger/disgust` | no, 0/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 1.96), Jaw drop (intensity: 1.15), Upper lip raiser (intensity: 1.03), Dimpler (intensity: 0.86)*

### MEL-48  ·  gold `surprise`  ·  dialogue 1328, utterance 3

> **Tag:** “If this is your idea of sexy talk?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | 1/5 seeds |
| generative | `disgust/surprise` | 4/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl/emoberta fell back to neutral, the majority label, rather than committing to surprise
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 2.45), Cheek raiser (intensity: 1.51), Lip corner puller (intensity: 1.12), Brow lowerer (intensity: 0.99), Lips part (intensity: 0.94)*

### MEL-49  ·  gold `surprise`  ·  dialogue 1331, utterance 9

> **Monica:** “What do you mean?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral/surprise` | 2/5 seeds |
| emoberta | `neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 2.74), Cheek raiser (intensity: 1.53), Dimpler (intensity: 1.27), Jaw drop (intensity: 1.21), Lip corner puller (intensity: 0.87)*

### MEL-50  ·  gold `sadness`  ·  dialogue 1352, utterance 12

> **Rachel:** “Well, yeah, yknow how Ross and I were on again, off again, on again, off again?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `sadness` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `sadness` | yes, 5/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner depressor/Brow lowerer/Inner brow raiser, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lip corner depressor (intensity: 4.24), Brow lowerer (intensity: 3.59), Lips part (intensity: 1.72), Inner brow raiser (intensity: 0.92), Lid tightener (intensity: 0.80)*

### MEL-51  ·  gold `sadness`  ·  dialogue 1361, utterance 5

> **Rachel:** “Really its nothing. Im just”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral/sadness` | 4/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `neutral/sadness` | 2/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* generative/emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner depressor, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with moderate energy, stable voice, rough tone, and moderate background noise.*
- Visual cue: *- Lip corner depressor (intensity: 1.84), Lid tightener (intensity: 0.84), Jaw drop (intensity: 0.83), Lip tightener (intensity: 0.80)*

### MEL-52  ·  gold `sadness`  ·  dialogue 1386, utterance 4

> **Phoebe:** “Yes, but I wanted you to want to live with me, but okay, if you're having so much fun over here”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `sadness` | yes, 5/5 seeds |
| spcl | `anger/neutral` | no, 0/5 seeds |
| emoberta | `anger/neutral/sadness` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/spcl fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to anger/neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Inner brow raiser/Brow lowerer, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, slightly unstable voice, clear tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 1.85), Lips part (intensity: 1.75), Inner brow raiser (intensity: 1.28), Chin raiser (intensity: 1.24), Upper lip raiser (intensity: 1.19), Brow lowerer (intensity: 1.13), Lip stretcher (intensity: 0.87)*

### MEL-53  ·  gold `joy`  ·  dialogue 1400, utterance 3

> **Rachel:** “I know!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `joy/surprise` | 1/5 seeds |
| emoberta | `joy/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen/generative fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Dimpler (intensity: 4.31), Upper lip raiser (intensity: 2.73), Lip corner depressor (intensity: 2.62), Lid tightener (intensity: 1.98), Jaw drop (intensity: 1.78), Chin raiser (intensity: 1.20), Cheek raiser (intensity: 1.03), Lip corner puller (intensity: 0.96)*

### MEL-54  ·  gold `joy`  ·  dialogue 1154, utterance 2

> **Joey:** “Push 'em out, push 'em out, harder, harder.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `joy` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `anger/joy` | 4/5 seeds |
| emoberta | `anger/joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 1.63), Dimpler (intensity: 1.46), Upper lip raiser (intensity: 0.89), Lip corner depressor (intensity: 0.89), Cheek raiser (intensity: 0.87)*

### MEL-55  ·  gold `joy`  ·  dialogue 1165, utterance 12

> **Chandler:** “Thats laughter.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `joy` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to joy
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 2.78), Blink (intensity: 2.50), Lip stretcher (intensity: 1.87), Upper lip raiser (intensity: 1.80), Cheek raiser (intensity: 1.75), Lips part (intensity: 1.68), Jaw drop (intensity: 1.63)*

### MEL-56  ·  gold `joy`  ·  dialogue 1167, utterance 2

> **Joey:** “Yeah!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy/surprise` | 4/5 seeds |
| emoberta | `joy/neutral/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Brow lowerer (intensity: 2.18), Lips part (intensity: 1.99), Lid tightener (intensity: 1.38), Lip stretcher (intensity: 1.21), Upper lip raiser (intensity: 1.07), Cheek raiser (intensity: 0.88), Blink (intensity: 0.88)*

### MEL-57  ·  gold `surprise`  ·  dialogue 1174, utterance 6

> **Phoebe:** “So your brother's straigh huh? Seriously.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/surprise` | 2/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with moderate energy, shaky voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 4.61), Lid tightener (intensity: 3.85), Dimpler (intensity: 3.85), Cheek raiser (intensity: 2.06), Lip corner puller (intensity: 1.57), Lips part (intensity: 1.18)*

### MEL-58  ·  gold `joy`  ·  dialogue 1175, utterance 0

> **Chandler:** “Hey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy/neutral` | 4/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Inner brow raiser (intensity: 2.79), Lips part (intensity: 2.72), Chin raiser (intensity: 2.14), Lip corner depressor (intensity: 1.74), Nose wrinkler (intensity: 1.55), Lip stretcher (intensity: 1.52)*

### MEL-59  ·  gold `joy`  ·  dialogue 1176, utterance 0

> **Rachel:** “Hi!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to joy than to neutral/surprise on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 3.71), Lips part (intensity: 2.66), Cheek raiser (intensity: 1.56), Dimpler (intensity: 1.37), Chin raiser (intensity: 0.87), Lid tightener (intensity: 0.80)*

### MEL-60  ·  gold `joy`  ·  dialogue 1177, utterance 1

> **Rachel:** “Yeah!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, shaky voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.71), Lid tightener (intensity: 1.40), Dimpler (intensity: 1.32), Upper lip raiser (intensity: 1.09), Cheek raiser (intensity: 1.01)*

### MEL-61  ·  gold `surprise`  ·  dialogue 1183, utterance 4

> **Rachel:** “Ross's what?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/surprise` | 1/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `neutral/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 3.74), Upper lip raiser (intensity: 2.73), Cheek raiser (intensity: 2.14), Lip corner puller (intensity: 1.28), Chin raiser (intensity: 1.17), Nose wrinkler (intensity: 1.12), Lip tightener (intensity: 1.11)*

### MEL-62  ·  gold `surprise`  ·  dialogue 1185, utterance 8

> **Phoebe:** “Oh, what? What was it?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `neutral/surprise` | 4/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lip corner depressor (intensity: 3.89), Lip stretcher (intensity: 3.51), Lips part (intensity: 3.41), Chin raiser (intensity: 2.43), Cheek raiser (intensity: 1.14)*

### MEL-63  ·  gold `anger`  ·  dialogue 1186, utterance 1

> **Phoebe:** “Go back in time and listen to Phoebe!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger/joy/neutral` | 1/5 seeds |
| spcl | `anger` | yes, 5/5 seeds |
| emoberta | `anger/joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to anger
- *(R4)* the prosody descriptor sits closer to anger than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Brow lowerer (intensity: 2.18), Jaw drop (intensity: 2.09), Upper lip raiser (intensity: 1.22), Lips part (intensity: 0.85), Inner brow raiser (intensity: 0.80)*

### MEL-64  ·  gold `sadness`  ·  dialogue 1206, utterance 6

> **Monica:** “Because shes not gonna get to keep the babies.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `sadness` | yes, 5/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `sadness` | yes, 5/5 seeds |
| emoberta | `sadness` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Lip tightener (intensity: 3.88), Chin raiser (intensity: 2.67), Nose wrinkler (intensity: 1.62), Upper lip raiser (intensity: 1.23), Lid tightener (intensity: 1.08)*

### MEL-65  ·  gold `surprise`  ·  dialogue 1206, utterance 8

> **Monica:** “Wait a minute!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `fear/surprise` | 3/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, slightly unstable voice, clear tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 3.25), Upper lip raiser (intensity: 3.05), Dimpler (intensity: 1.66), Nose wrinkler (intensity: 1.37), Cheek raiser (intensity: 1.29), Lid tightener (intensity: 1.20)*

### MEL-66  ·  gold `joy`  ·  dialogue 1211, utterance 1

> **Monica:** “Hey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 3/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 1.66), Lips part (intensity: 1.40), Lip tightener (intensity: 1.28), Brow lowerer (intensity: 1.07)*

### MEL-67  ·  gold `surprise`  ·  dialogue 1211, utterance 7

> **Chandler:** “Oh right!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `joy/surprise` | 1/5 seeds |
| emoberta | `joy/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 2.15), Upper lip raiser (intensity: 1.80), Cheek raiser (intensity: 1.77), Dimpler (intensity: 1.58), Brow lowerer (intensity: 1.52), Lid tightener (intensity: 1.29), Jaw drop (intensity: 1.28), Lip corner depressor (intensity: 1.20), Inner brow raiser (intensity: 1.18), Li*

### MEL-68  ·  gold `anger`  ·  dialogue 1218, utterance 6

> **Chandler:** “Its Clint. Its Clint!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger` | yes, 5/5 seeds |
| generative | `anger/joy` | 3/5 seeds |
| spcl | `anger/joy` | 1/5 seeds |
| emoberta | `joy/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Brow lowerer/Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to anger, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with low energy, slightly unstable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Brow lowerer (intensity: 2.03), Cheek raiser (intensity: 1.62), Lid tightener (intensity: 1.46), Upper lip raiser (intensity: 1.40), Chin raiser (intensity: 0.95), Dimpler (intensity: 0.88)*

### MEL-69  ·  gold `anger`  ·  dialogue 1221, utterance 1

> **Joey:** “Rach, I told you everything I knew last night!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `anger` | yes, 5/5 seeds |
| emoberta | `anger/joy` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to anger
- *(R5)* the visual block contains Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 2.76), Lid tightener (intensity: 2.64), Upper lip raiser (intensity: 2.59), Lip stretcher (intensity: 2.36), Jaw drop (intensity: 1.32), Lips part (intensity: 1.13)*

### MEL-70  ·  gold `joy`  ·  dialogue 1224, utterance 2

> **Joey:** “My whole familys from Naples!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lips part (intensity: 1.70), Upper lip raiser (intensity: 0.96), Jaw drop (intensity: 0.90)*

### MEL-71  ·  gold `joy`  ·  dialogue 1224, utterance 12

> **Joey:** “One hundred percent natural!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 3/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with low energy, slightly unstable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.15), Outer brow raiser (intensity: 1.89), Brow lowerer (intensity: 1.85), Chin raiser (intensity: 1.45), Jaw drop (intensity: 0.98), Inner brow raiser (intensity: 0.91), Dimpler (intensity: 0.91), Lips part (intensity: 0.81)*

### MEL-72  ·  gold `joy`  ·  dialogue 1225, utterance 1

> **Rachel:** “Okay!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- No significant facial expressions detected*

### MEL-73  ·  gold `anger`  ·  dialogue 1246, utterance 9

> **Joey:** “Why should I help you?!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `anger/surprise` | 3/5 seeds |
| emoberta | `anger/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to anger
- *(R4)* the prosody descriptor sits closer to anger than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer/Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, stable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Brow lowerer (intensity: 1.80), Lid tightener (intensity: 0.96)*

### MEL-74  ·  gold `joy`  ·  dialogue 1248, utterance 1

> **Guest #1:** “See ya Phoebe! Oh and hey, thanks for chipping in!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Cheek raiser (intensity: 3.57), Dimpler (intensity: 3.49), Lip corner puller (intensity: 2.27), Upper lip raiser (intensity: 1.92), Brow lowerer (intensity: 1.76), Lips part (intensity: 1.71)*

### MEL-75  ·  gold `surprise`  ·  dialogue 1248, utterance 4

> **Ross:** “Phoebe! I can't believe you gave them money! I thought you agreed it was totally unreasonable that they asked me for that money!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `anger` | no, 0/5 seeds |
| generative | `anger/surprise` | 3/5 seeds |
| spcl | `anger/surprise` | 1/5 seeds |
| emoberta | `anger/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 3.35), Lip corner puller (intensity: 1.64), Cheek raiser (intensity: 1.37), Upper lip raiser (intensity: 1.19), Lips part (intensity: 1.03)*

### MEL-76  ·  gold `anger`  ·  dialogue 1248, utterance 5

> **Phoebe:** “Yeah, but they didn't ask me!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `anger` | yes, 5/5 seeds |
| emoberta | `anger/surprise` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to anger
- *(R4)* the prosody descriptor sits closer to anger than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 2.68), Lips part (intensity: 2.06), Dimpler (intensity: 1.81), Upper lip raiser (intensity: 1.50), Lip corner puller (intensity: 1.38), Cheek raiser (intensity: 1.20), Blink (intensity: 0.90)*

### MEL-77  ·  gold `joy`  ·  dialogue 1248, utterance 14

> **Steve:** “Oh hey, Pheebs!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 2.92), Lips part (intensity: 2.08), Lip corner depressor (intensity: 2.01), Lip stretcher (intensity: 1.62), Lip corner puller (intensity: 1.06), Upper lip raiser (intensity: 0.87)*

### MEL-78  ·  gold `joy`  ·  dialogue 1248, utterance 15

> **Phoebe:** “Hey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/surprise` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip tightener (intensity: 2.47), Chin raiser (intensity: 1.74), Lid tightener (intensity: 1.70), Jaw drop (intensity: 1.49), Lip corner puller (intensity: 1.32), Upper lip raiser (intensity: 1.11), Lip corner depressor (intensity: 1.05)*

### MEL-79  ·  gold `joy`  ·  dialogue 1249, utterance 2

> **Joey:** “Whaddya think? Today's the big day!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Outer brow raiser (intensity: 2.80), Upper lid raiser (intensity: 1.66), Inner brow raiser (intensity: 1.53), Brow lowerer (intensity: 1.17)*

### MEL-80  ·  gold `joy`  ·  dialogue 1254, utterance 0

> **Phoebe:** “Hey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R4)* the prosody descriptor sits closer to joy than to neutral/surprise on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lip stretcher (intensity: 3.18), Jaw drop (intensity: 2.79), Chin raiser (intensity: 2.44), Blink (intensity: 1.44), Lid tightener (intensity: 1.16)*

### MEL-81  ·  gold `joy`  ·  dialogue 1256, utterance 0

> **Ross:** “Hey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `anger/joy/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 2.66), Dimpler (intensity: 2.59), Jaw drop (intensity: 1.46), Lid tightener (intensity: 1.34), Outer brow raiser (intensity: 1.24), Brow lowerer (intensity: 1.12), Lip corner puller (intensity: 0.96)*

### MEL-82  ·  gold `surprise`  ·  dialogue 1256, utterance 3

> **Joey:** “Sure. What? About uh, you showering with your mom?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `surprise` | yes, 5/5 seeds |
| generative | `neutral/surprise` | 3/5 seeds |
| spcl | `neutral/surprise` | 2/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 1.82), Lid tightener (intensity: 1.62), Dimpler (intensity: 1.49), Jaw drop (intensity: 1.10), Upper lip raiser (intensity: 0.88), Brow lowerer (intensity: 0.83)*

### MEL-83  ·  gold `joy`  ·  dialogue 1261, utterance 3

> **Phoebe:** “Hi. Y'know in England this car would be on the other side of the store.  Woo!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy/surprise` | 4/5 seeds |
| emoberta | `joy/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 2.84), Jaw drop (intensity: 2.27), Lips part (intensity: 1.33), Upper lip raiser (intensity: 1.22), Dimpler (intensity: 1.07), Lip corner puller (intensity: 1.02), Lid tightener (intensity: 0.96), Brow lowerer (intensity: 0.92)*

### MEL-84  ·  gold `surprise`  ·  dialogue 1265, utterance 14

> **Guy:** “Im sorry, its just that youre so incredibly beautiful.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `fear/joy/surprise` | 1/5 seeds |
| generative | `joy/surprise` | 2/5 seeds |
| spcl | `joy/surprise` | 1/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 3.44), Upper lip raiser (intensity: 2.45), Cheek raiser (intensity: 2.11), Dimpler (intensity: 2.00), Lip corner puller (intensity: 1.59), Lips part (intensity: 0.91)*

### MEL-85  ·  gold `joy`  ·  dialogue 1266, utterance 2

> **Joey:** “That's right baby.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy/neutral` | 2/5 seeds |
| emoberta | `joy/neutral` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with low energy, stable voice, rough tone, and minimal background noise.*
- Visual cue: *- No significant facial expressions detected*

### MEL-86  ·  gold `joy`  ·  dialogue 1273, utterance 0

> **Chandler:** “Sure!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy/neutral` | 4/5 seeds |
| emoberta | `joy/neutral/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Blink (intensity: 2.70), Lip corner puller (intensity: 2.17), Lips part (intensity: 1.71), Lid tightener (intensity: 1.56), Inner brow raiser (intensity: 1.47), Dimpler (intensity: 1.35), Outer brow raiser (intensity: 1.32), Cheek raiser (intensity: 1.26), Upper lip raiser (intensity: 1.19), Brow *

### MEL-87  ·  gold `surprise`  ·  dialogue 1275, utterance 1

> **Monica:** “Why?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | 3/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to surprise

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, slightly unstable voice, rough tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 2.38), Lips part (intensity: 2.14), Upper lip raiser (intensity: 1.91), Cheek raiser (intensity: 1.55), Dimpler (intensity: 1.22), Brow lowerer (intensity: 1.18), Chin raiser (intensity: 1.00)*

### MEL-88  ·  gold `anger`  ·  dialogue 1279, utterance 12

> **Rachel:** “Get up!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger` | yes, 5/5 seeds |
| generative | `anger` | yes, 5/5 seeds |
| spcl | `anger` | yes, 5/5 seeds |
| emoberta | `joy/neutral/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to anger
- *(R4)* the prosody descriptor sits closer to anger than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer joy has the opposite valence sign to anger, not merely the wrong intensity

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 2.72), Lip corner depressor (intensity: 2.09), Nose wrinkler (intensity: 1.05)*

### MEL-89  ·  gold `joy`  ·  dialogue 1279, utterance 13

> **Paul:** “Here you go honey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, slightly unstable voice, rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 2.08), Dimpler (intensity: 1.16), Lips part (intensity: 1.11)*

### MEL-90  ·  gold `surprise`  ·  dialogue 1285, utterance 9

> **Nurse:** “A doctor at this hospital?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Blink (intensity: 2.04), Lips part (intensity: 1.40), Upper lip raiser (intensity: 1.35), Jaw drop (intensity: 1.16), Lip corner puller (intensity: 1.06), Brow lowerer (intensity: 1.00), Dimpler (intensity: 0.80)*

### MEL-91  ·  gold `joy`  ·  dialogue 1285, utterance 16

> **Joey:** “816, thank you!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 4/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `anger/joy` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.49), Lip tightener (intensity: 1.34)*

### MEL-92  ·  gold `joy`  ·  dialogue 1292, utterance 4

> **Jill:** “Hey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with high energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.92), Lid tightener (intensity: 1.79), Dimpler (intensity: 1.53), Jaw drop (intensity: 0.88)*

### MEL-93  ·  gold `joy`  ·  dialogue 1292, utterance 8

> **Rachel:** “Yeah I know, and I bet you thought it would be weird. But its not!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 2/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, slightly unstable voice, clear tone, and moderate background noise.*
- Visual cue: *- Dimpler (intensity: 3.01), Lip corner puller (intensity: 2.70), Cheek raiser (intensity: 2.37), Upper lip raiser (intensity: 2.36), Lip stretcher (intensity: 2.36), Lid tightener (intensity: 2.35), Inner brow raiser (intensity: 2.09), Outer brow raiser (intensity: 1.53), Lip tightener (intensity: *

### MEL-94  ·  gold `anger`  ·  dialogue 1297, utterance 10

> **Monica:** “WhatWhy wouldnt you want me at your wedding?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `anger` | yes, 5/5 seeds |
| generative | `anger/surprise` | 3/5 seeds |
| spcl | `anger/surprise` | 2/5 seeds |
| emoberta | `neutral/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to anger
- *(R4)* the prosody descriptor sits closer to anger than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 0.89)*

### MEL-95  ·  gold `surprise`  ·  dialogue 1298, utterance 1

> **Gary:** “Hey Chandler, what are you doing here?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/surprise` | 4/5 seeds |
| spcl | `neutral/surprise` | 4/5 seeds |
| emoberta | `neutral/surprise` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 3.59), Lip corner depressor (intensity: 2.71), Lip stretcher (intensity: 2.02), Brow lowerer (intensity: 1.65), Lid tightener (intensity: 1.49), Cheek raiser (intensity: 1.14), Dimpler (intensity: 0.86)*

### MEL-96  ·  gold `surprise`  ·  dialogue 1298, utterance 3

> **Gary:** “Yeah?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/surprise` | 1/5 seeds |
| spcl | `neutral/surprise` | 1/5 seeds |
| emoberta | `neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lip tightener (intensity: 1.44), Brow lowerer (intensity: 1.42), Upper lip raiser (intensity: 1.05), Lip corner puller (intensity: 0.91), Lip stretcher (intensity: 0.82)*

### MEL-97  ·  gold `joy`  ·  dialogue 1307, utterance 16

> **Mona:** “Yeah, yknow. Happy holidays from Mona and Ross. Itll be cute, okay?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `joy` | yes, 5/5 seeds |
| generative | `joy/neutral` | 4/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with high energy, shaky voice, clear tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 3.04), Lip corner puller (intensity: 2.65), Lips part (intensity: 2.42), Upper lip raiser (intensity: 2.12), Dimpler (intensity: 1.98), Cheek raiser (intensity: 1.86), Blink (intensity: 1.79), Lid tightener (intensity: 1.19)*

### MEL-98  ·  gold `surprise`  ·  dialogue 1319, utterance 0

> **Chandler:** “You still haven’t told Rachel you weren’t really  proposing?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `anger/neutral` | no, 0/5 seeds |
| generative | `neutral/surprise` | 1/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `neutral/surprise` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.61), Chin raiser (intensity: 2.61), Lips part (intensity: 2.24), Lip stretcher (intensity: 1.92), Lip corner depressor (intensity: 1.67), Jaw drop (intensity: 1.43), Inner brow raiser (intensity: 0.90)*

### MEL-99  ·  gold `surprise`  ·  dialogue 1322, utterance 15

> **Monica:** “Theres a dude?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- No significant facial expressions detected*

### MEL-100  ·  gold `joy`  ·  dialogue 1324, utterance 4

> **Director:** “Alright were back! Ten seconds left here we go! Ten! Nine! Eight! Seven!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 3/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- low-pitched, highly expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Jaw drop (intensity: 3.29), Lip corner depressor (intensity: 2.68), Chin raiser (intensity: 2.50), Lip tightener (intensity: 2.14), Dimpler (intensity: 1.85), Blink (intensity: 1.82), Lips part (intensity: 1.02)*

### MEL-101  ·  gold `sadness`  ·  dialogue 1326, utterance 11

> **Monica:** “No-no, its not okay!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `sadness` | yes, 5/5 seeds |
| generative | `anger/sadness` | 1/5 seeds |
| spcl | `anger` | no, 0/5 seeds |
| emoberta | `anger/sadness` | 1/5 seeds |

**Why ProCL wins:**
- *(R5)* the visual block contains Lip corner depressor, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, stable voice, rough tone, and moderate background noise.*
- Visual cue: *- Dimpler (intensity: 1.14), Lip corner depressor (intensity: 1.06), Blink (intensity: 1.02), Lip corner puller (intensity: 0.89)*

### MEL-102  ·  gold `surprise`  ·  dialogue 1328, utterance 2

> **Rachel:** “Okay.  Oh wait! Umm, did you send those contracts to Milan?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/surprise` | 1/5 seeds |
| spcl | `neutral/surprise` | 3/5 seeds |
| emoberta | `neutral/surprise` | 4/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with low energy, stable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 2.32), Inner brow raiser (intensity: 1.68), Jaw drop (intensity: 1.61), Lips part (intensity: 1.16), Lip tightener (intensity: 0.87)*

### MEL-103  ·  gold `joy`  ·  dialogue 1334, utterance 2

> **Phoebe:** “Hi!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with high energy, shaky voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 2.48), Chin raiser (intensity: 1.98), Inner brow raiser (intensity: 1.53), Lips part (intensity: 1.51), Upper lip raiser (intensity: 0.98), Outer brow raiser (intensity: 0.85)*

### MEL-104  ·  gold `joy`  ·  dialogue 1338, utterance 3

> **Joey:** “Hey Ross! Listen, do you want to go see that new Imax movie on tide pools?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 2/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, moderately expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 2.32), Upper lip raiser (intensity: 1.30), Lip corner depressor (intensity: 1.10), Lip corner puller (intensity: 1.03), Lips part (intensity: 0.92), Lip tightener (intensity: 0.87), Jaw drop (intensity: 0.86)*

### MEL-105  ·  gold `joy`  ·  dialogue 1340, utterance 3

> **Nancy:** “She is kidding, but don't ever disagree with her again. Okay, now I'm kidding!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `joy/neutral` | 2/5 seeds |
| generative | `joy/neutral` | 3/5 seeds |
| spcl | `anger` | no, 0/5 seeds |
| emoberta | `anger/joy` | 1/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding
- *(R8)* the comparator answer anger has the opposite valence sign to joy, not merely the wrong intensity

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip tightener (intensity: 4.84), Jaw drop (intensity: 4.79), Lip corner depressor (intensity: 4.35), Chin raiser (intensity: 2.28), Lips part (intensity: 1.76), Brow lowerer (intensity: 1.44), Inner brow raiser (intensity: 0.93)*

### MEL-106  ·  gold `joy`  ·  dialogue 1342, utterance 0

> **Joey:** “All right!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `anger/joy/neutral` | 3/5 seeds |
| emoberta | `joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with moderate energy, stable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 5.00), Lips part (intensity: 5.00), Jaw drop (intensity: 3.88), Lid tightener (intensity: 1.71)*

### MEL-107  ·  gold `joy`  ·  dialogue 1342, utterance 1

> **Joey:** “Westminster Abbey!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy/neutral` | 4/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, shaky voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 1.67), Lip stretcher (intensity: 1.67), Chin raiser (intensity: 1.33)*

### MEL-108  ·  gold `surprise`  ·  dialogue 1345, utterance 7

> **Chandler:** “This is going in your book?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/surprise` | 1/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `anger/neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, shaky voice, rough tone, and moderate background noise.*
- Visual cue: *- Brow lowerer (intensity: 2.07), Blink (intensity: 1.73), Inner brow raiser (intensity: 1.69)*

### MEL-109  ·  gold `joy`  ·  dialogue 1351, utterance 6

> **Joey:** “Yes, now is when you swoop!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 4/5 seeds |
| spcl | `anger/joy` | 4/5 seeds |
| emoberta | `anger/joy` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, shaky voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.46), Lips part (intensity: 2.03), Brow lowerer (intensity: 1.85), Dimpler (intensity: 1.63), Jaw drop (intensity: 1.46), Nose wrinkler (intensity: 0.86)*

### MEL-110  ·  gold `joy`  ·  dialogue 1354, utterance 2

> **Joey:** “Oh yeah!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lip tightener (intensity: 2.59), Upper lip raiser (intensity: 2.32), Dimpler (intensity: 1.99), Lip corner puller (intensity: 1.96), Lid tightener (intensity: 1.77), Cheek raiser (intensity: 1.52), Brow lowerer (intensity: 0.83)*

### MEL-111  ·  gold `anger`  ·  dialogue 1359, utterance 4

> **Chandler:** “Y'know, how did I get this reputation as a dropper? Okay? I'm”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `anger` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `anger/neutral` | 1/5 seeds |
| spcl | `anger/fear` | 4/5 seeds |
| emoberta | `anger/neutral` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to anger
- *(R4)* the prosody descriptor sits closer to anger than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lid tightener, conventionally read as consistent with anger, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lid tightener (intensity: 3.93), Upper lip raiser (intensity: 2.73), Jaw drop (intensity: 2.14), Lips part (intensity: 1.84), Cheek raiser (intensity: 1.03)*

### MEL-112  ·  gold `sadness`  ·  dialogue 1361, utterance 11

> **Rachel:** “Im just saying that yknow, someday Ross is gonna meet somebody andhes gonna have his own life. Right?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `sadness` | yes, 5/5 seeds |
| generative | `neutral/sadness` | 1/5 seeds |
| spcl | `neutral/sadness` | 4/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Inner brow raiser, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Blink (intensity: 2.47), Lid tightener (intensity: 1.44), Inner brow raiser (intensity: 1.31), Lip corner puller (intensity: 1.01), Lips part (intensity: 0.96)*

### MEL-113  ·  gold `joy`  ·  dialogue 1363, utterance 5

> **Phoebe:** “Hi!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- high-pitched, highly expressive speech with high energy, slightly unstable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 2.92), Chin raiser (intensity: 1.72), Lips part (intensity: 1.54), Lip tightener (intensity: 1.09)*

### MEL-114  ·  gold `joy`  ·  dialogue 1367, utterance 7

> **Mr. Treeger:** “: Yeah!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 3/5 seeds |
| spcl | `anger/joy` | 4/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 4.69), Jaw drop (intensity: 1.95), Brow lowerer (intensity: 1.30), Lip corner depressor (intensity: 0.85), Inner brow raiser (intensity: 0.82)*

### MEL-115  ·  gold `sadness`  ·  dialogue 1374, utterance 4

> **Rachel:** “Yeah, I know...  ..I'm I'm just not that bright either.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `sadness` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `neutral/sadness` | 2/5 seeds |
| spcl | `neutral/sadness` | 1/5 seeds |
| emoberta | `neutral/sadness` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to sadness
- *(R4)* the prosody descriptor sits closer to sadness than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Brow lowerer, conventionally read as consistent with sadness, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.81), Cheek raiser (intensity: 1.01), Brow lowerer (intensity: 0.83)*

### MEL-116  ·  gold `surprise`  ·  dialogue 1375, utterance 10

> **Rachel:** “I thought I was making him filet mignon?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `fear/surprise` | 4/5 seeds |
| emoberta | `neutral/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.66), Lid tightener (intensity: 2.36), Brow lowerer (intensity: 1.41), Jaw drop (intensity: 0.92)*

### MEL-117  ·  gold `surprise`  ·  dialogue 1380, utterance 1

> **Rachel:** “Monica, number one, I dont think Ben understands the concept of bribery, and number two, I...   What?!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `anger/surprise` | 3/5 seeds |
| emoberta | `surprise` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to surprise
- *(R5)* the visual block contains Upper lid raiser/Outer brow raiser, conventionally read as consistent with surprise, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lid tightener (intensity: 5.00), Lip tightener (intensity: 5.00), Inner brow raiser (intensity: 3.41), Upper lid raiser (intensity: 3.40), Dimpler (intensity: 3.34), Jaw drop (intensity: 3.18), Upper lip raiser (intensity: 2.59), Outer brow raiser (intensity: 2.57), Chin raiser (intensity: 1.82), *

### MEL-118  ·  gold `joy`  ·  dialogue 1384, utterance 13

> **Chandler:** “Ohhh-hoo, funny story!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.91), Chin raiser (intensity: 1.93), Lip corner depressor (intensity: 1.37), Dimpler (intensity: 1.12)*

### MEL-119  ·  gold `joy`  ·  dialogue 1389, utterance 0

> **Joey:** “Mmmm. Good.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `joy/neutral` | 4/5 seeds |
| generative | `neutral` | no, 0/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* generative fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces

- Pattern: short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with low energy, shaky voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.65), Dimpler (intensity: 1.45), Lip corner puller (intensity: 1.44), Cheek raiser (intensity: 1.27)*

### MEL-120  ·  gold `joy`  ·  dialogue 1393, utterance 9

> **Joey:** “No. No, Im Joey Tribbiani; we did a scene together yesterday. I-Im the guy in the coma!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy/neutral` | 1/5 seeds |
| spcl | `joy/neutral` | 4/5 seeds |
| emoberta | `joy/neutral/surprise` | 1/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with high energy, stable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Lip tightener (intensity: 4.00), Lip corner depressor (intensity: 3.23), Chin raiser (intensity: 2.95), Jaw drop (intensity: 2.41), Upper lip raiser (intensity: 2.12), Outer brow raiser (intensity: 1.43), Lip corner puller (intensity: 1.36), Dimpler (intensity: 1.21), Lips part (intensity: 1.09), *

### MEL-121  ·  gold `joy`  ·  dialogue 1394, utterance 1

> **Joey:** “Yeah!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lip corner depressor (intensity: 3.26), Brow lowerer (intensity: 2.05), Lid tightener (intensity: 1.86), Chin raiser (intensity: 1.83), Upper lip raiser (intensity: 1.68)*

### MEL-122  ·  gold `joy`  ·  dialogue 1394, utterance 6

> **Woman:** “Hi!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.57), Lip corner depressor (intensity: 2.16)*

### MEL-123  ·  gold `joy`  ·  dialogue 1395, utterance 4

> **Chandler:** “There you go!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R5)* the visual block contains Cheek raiser/Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Outer brow raiser (intensity: 3.48), Lips part (intensity: 2.38), Cheek raiser (intensity: 2.35), Dimpler (intensity: 1.95), Jaw drop (intensity: 1.86), Lip corner puller (intensity: 1.28), Inner brow raiser (intensity: 1.25), Upper lid raiser (intensity: 1.20)*

### MEL-124  ·  gold `surprise`  ·  dialogue 1407, utterance 7

> **Ross:** “What is that?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | 1/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to surprise
- *(R4)* the prosody descriptor sits closer to surprise than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- moderate-pitched, stable speech with high energy, slightly unstable voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.52), Lips part (intensity: 2.10), Lip stretcher (intensity: 1.72), Inner brow raiser (intensity: 1.70), Lip corner depressor (intensity: 1.11), Brow lowerer (intensity: 1.06)*

### MEL-125  ·  gold `joy`  ·  dialogue 1414, utterance 2

> **Joey:** “Thanks!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Chin raiser (intensity: 3.10), Brow lowerer (intensity: 1.49), Jaw drop (intensity: 1.42), Lid tightener (intensity: 1.35), Lip tightener (intensity: 0.90)*

### MEL-126  ·  gold `joy`  ·  dialogue 1414, utterance 4

> **Joey:** “Done!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lips part (intensity: 2.17), Dimpler (intensity: 2.08), Brow lowerer (intensity: 1.40), Jaw drop (intensity: 1.39), Lid tightener (intensity: 1.26), Lip corner puller (intensity: 1.11), Blink (intensity: 0.82)*

### MEL-127  ·  gold `joy`  ·  dialogue 1415, utterance 7

> **Monica:** “Oh, these are gonna go in my permanent collection.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `joy` | yes, 5/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `neutral` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R2)* emoberta fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller/Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, confusable intensity pair
- Audio cue: *- high-pitched, stable speech with moderate energy, stable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.63), Upper lip raiser (intensity: 2.29), Dimpler (intensity: 2.03), Cheek raiser (intensity: 1.69), Lips part (intensity: 1.37), Lid tightener (intensity: 0.93)*

### MEL-128  ·  gold `joy`  ·  dialogue 1427, utterance 4

> **Joey:** “Yeah!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `neutral` | no, 0/5 seeds |
| generative | `joy` | yes, 5/5 seeds |
| spcl | `joy` | yes, 5/5 seeds |
| emoberta | `joy` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R2)* frozen fell back to neutral, the majority label, rather than committing to joy
- *(R5)* the visual block contains Cheek raiser, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 1.83), Cheek raiser (intensity: 1.65), Lid tightener (intensity: 1.50), Dimpler (intensity: 1.11), Chin raiser (intensity: 1.03)*

### MEL-129  ·  gold `surprise`  ·  dialogue 1431, utterance 1

> **Phoebe:** “Oh Willies still alive!”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `surprise` | yes, 5/5 seeds |
| frozen | `joy` | no, 0/5 seeds |
| generative | `surprise` | yes, 5/5 seeds |
| spcl | `surprise` | yes, 5/5 seeds |
| emoberta | `joy/surprise` | 4/5 seeds |

**Why ProCL wins:**
- *(R3)* the comparator error stays inside the joy/surprise intensity pair, a distinction ProCL's multiple prototypes per class separate
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- low-pitched, stable speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 1.83), Cheek raiser (intensity: 1.42), Chin raiser (intensity: 1.24)*

### MEL-130  ·  gold `joy`  ·  dialogue 1431, utterance 3

> **Monica:** “Oh, my mom called, theyre gonna run our engagement announcement in the local paper, so were looking for a good picture of us.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `joy` | yes, 5/5 seeds |
| frozen | `joy/neutral` | 4/5 seeds |
| generative | `joy/neutral` | 3/5 seeds |
| spcl | `neutral` | no, 0/5 seeds |
| emoberta | `joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R2)* spcl fell back to neutral, the majority label, rather than committing to joy
- *(R4)* the prosody descriptor sits closer to joy than to neutral on arousal, so the audio block carries the evidence the comparator missed
- *(R5)* the visual block contains Lip corner puller, conventionally read as consistent with joy, after discarding units that speech itself produces
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, confusable intensity pair
- Audio cue: *- moderate-pitched, highly expressive speech with low energy, stable voice, rough tone, and minimal background noise.*
- Visual cue: *- Jaw drop (intensity: 3.09), Chin raiser (intensity: 2.02), Dimpler (intensity: 1.65), Upper lip raiser (intensity: 1.49), Lips part (intensity: 1.40), Lip corner puller (intensity: 1.25), Blink (intensity: 0.93)*

### MEL-131  ·  gold `neutral`  ·  dialogue 1264, utterance 14

> **Joey:** “No, no. He said "When are you gonna grow up and start being a mom?"”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| spcl | `anger` | no, 0/5 seeds |
| emoberta | `anger` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to anger on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, neutral gold
- Audio cue: *- low-pitched, stable speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.88), Brow lowerer (intensity: 2.12), Lips part (intensity: 1.79), Jaw drop (intensity: 0.92), Dimpler (intensity: 0.89), Lid tightener (intensity: 0.86)*

### MEL-132  ·  gold `neutral`  ·  dialogue 1165, utterance 13

> **Monica:** “Why do you do it?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `surprise` | no, 0/5 seeds |
| emoberta | `neutral/surprise` | 3/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, neutral gold
- Audio cue: *- low-pitched, moderately expressive speech with high energy, slightly unstable voice, slightly rough tone, and noticeable background noise.*
- Visual cue: *- Lip corner puller (intensity: 3.04), Cheek raiser (intensity: 2.86), Upper lip raiser (intensity: 2.51), Dimpler (intensity: 1.88), Lips part (intensity: 1.64), Lid tightener (intensity: 1.62), Brow lowerer (intensity: 0.89)*

### MEL-133  ·  gold `neutral`  ·  dialogue 1180, utterance 1

> **Phoebe:** “Hi.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `joy/neutral` | 3/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- low-pitched, highly expressive speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Chin raiser (intensity: 0.83)*

### MEL-134  ·  gold `neutral`  ·  dialogue 1206, utterance 1

> **Rachel:** “Little village people.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `joy` | no, 0/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- moderate-pitched, moderately expressive speech with high energy, shaky voice, rough tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.19), Dimpler (intensity: 1.80), Lid tightener (intensity: 1.79), Cheek raiser (intensity: 1.72), Lip corner puller (intensity: 1.55), Lips part (intensity: 1.51), Jaw drop (intensity: 0.94)*

### MEL-135  ·  gold `neutral`  ·  dialogue 1256, utterance 1

> **Joey:** “Hey.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- low-pitched, stable speech with moderate energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Lips part (intensity: 2.50), Dimpler (intensity: 2.34), Jaw drop (intensity: 1.87), Lid tightener (intensity: 1.33), Brow lowerer (intensity: 1.23), Outer brow raiser (intensity: 0.97), Lip corner puller (intensity: 0.89)*

### MEL-136  ·  gold `neutral`  ·  dialogue 1275, utterance 4

> **Chandler:** “That's”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `joy` | no, 0/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- high-pitched, highly expressive speech with high energy, slightly unstable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.34), Lid tightener (intensity: 2.19), Lips part (intensity: 2.13), Blink (intensity: 1.75), Cheek raiser (intensity: 1.32), Lip corner depressor (intensity: 1.30), Dimpler (intensity: 1.13), Lip stretcher (intensity: 0.86), Lip corner puller (intensity: 0.81)*

### MEL-137  ·  gold `neutral`  ·  dialogue 1282, utterance 4

> **Joey:** “People, people, people.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `joy/neutral` | 3/5 seeds |
| emoberta | `joy/sadness` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to joy on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, short generic turn, neutral gold
- Audio cue: *- low-pitched, moderately expressive speech with low energy, shaky voice, rough tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 1.97), Chin raiser (intensity: 1.88), Jaw drop (intensity: 1.75), Nose wrinkler (intensity: 0.95), Lips part (intensity: 0.94), Upper lid raiser (intensity: 0.91), Lip corner depressor (intensity: 0.89), Upper lip raiser (intensity: 0.86), Lip corner puller (intensity: 0.*

### MEL-138  ·  gold `neutral`  ·  dialogue 1348, utterance 3

> **Monica:** “It's okay. Chandler, are you afraid of me or something?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `fear` | no, 0/5 seeds |
| emoberta | `anger/neutral` | 4/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, neutral gold
- Audio cue: *- high-pitched, moderately expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lip corner puller (intensity: 2.35), Lid tightener (intensity: 1.73), Cheek raiser (intensity: 1.71), Upper lip raiser (intensity: 1.54), Dimpler (intensity: 1.40), Brow lowerer (intensity: 1.25), Blink (intensity: 1.25)*

### MEL-139  ·  gold `neutral`  ·  dialogue 1378, utterance 2

> **Chandler:** “Hey! Can you take a duck and a chick to the theatre?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `joy/surprise` | no, 0/5 seeds |
| emoberta | `joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional shift, neutral gold
- Audio cue: *- moderate-pitched, highly expressive speech with moderate energy, slightly unstable voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 2.20), Upper lip raiser (intensity: 2.19), Brow lowerer (intensity: 2.09), Jaw drop (intensity: 1.54), Lip tightener (intensity: 1.38), Lips part (intensity: 1.08), Lip stretcher (intensity: 0.99)*

### MEL-140  ·  gold `neutral`  ·  dialogue 1349, utterance 10

> **Ross:** “Magic 8 Ball, should I never see Rachel again?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral/sadness` | 4/5 seeds |
| spcl | `sadness` | no, 0/5 seeds |
| emoberta | `sadness` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC and EmoBERTa - published discriminative baselines reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- moderate-pitched, moderately expressive speech with low energy, slightly unstable voice, slightly rough tone, and minimal background noise.*
- Visual cue: *- Lip corner depressor (intensity: 5.00), Lips part (intensity: 5.00), Lip stretcher (intensity: 4.37), Chin raiser (intensity: 3.17), Upper lip raiser (intensity: 2.06)*

### MEL-141  ·  gold `neutral`  ·  dialogue 1192, utterance 4

> **Ross:** “Youre right, thanks for keeping me honest dad.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `joy/neutral` | 4/5 seeds |
| generative | `joy/neutral` | 3/5 seeds |
| spcl | `joy/neutral` | 1/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- low-pitched, moderately expressive speech with moderate energy, slightly unstable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lid tightener (intensity: 3.37), Upper lip raiser (intensity: 1.85), Lips part (intensity: 1.76), Cheek raiser (intensity: 1.69), Dimpler (intensity: 1.37), Jaw drop (intensity: 1.26)*

### MEL-142  ·  gold `neutral`  ·  dialogue 1196, utterance 4

> **Monica:** “Please, its a relief is what it is, is what it is.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `joy/sadness` | no, 0/5 seeds |
| emoberta | `joy/neutral/sadness` | 2/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- moderate-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Lip stretcher (intensity: 2.86), Lid tightener (intensity: 1.79), Dimpler (intensity: 1.18)*

### MEL-143  ·  gold `neutral`  ·  dialogue 1200, utterance 8

> **Monica:** “Hi.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `joy/neutral` | 3/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, short generic turn, neutral gold
- Audio cue: *- low-pitched, highly expressive speech with high energy, stable voice, clear tone, and noticeable background noise.*
- Visual cue: *- Jaw drop (intensity: 1.80), Blink (intensity: 1.47), Chin raiser (intensity: 1.33), Upper lip raiser (intensity: 1.26), Lip stretcher (intensity: 1.06), Outer brow raiser (intensity: 0.82)*

### MEL-144  ·  gold `neutral`  ·  dialogue 1278, utterance 2

> **Phoebe:** “HeyOoh, hows Hilda? Is she working out?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `joy/neutral/surprise` | 2/5 seeds |
| spcl | `joy/sadness/surprise` | no, 0/5 seeds |
| emoberta | `joy/neutral` | 2/5 seeds |

**Why ProCL wins:**
- *(R9)* SPCL-CL-ERC - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- high-pitched, highly expressive speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Inner brow raiser (intensity: 3.12), Outer brow raiser (intensity: 2.37), Upper lid raiser (intensity: 1.14)*

### MEL-145  ·  gold `neutral`  ·  dialogue 1290, utterance 3

> **Joey:** “What do you got there?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral/surprise` | 2/5 seeds |
| emoberta | `joy/surprise` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: emotional continuation, neutral gold
- Audio cue: *- moderate-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Chin raiser (intensity: 3.47), Lid tightener (intensity: 1.90), Inner brow raiser (intensity: 0.93)*

### MEL-146  ·  gold `neutral`  ·  dialogue 1349, utterance 11

> **Ross:** “Ask again later.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `anger` | no, 0/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to anger on arousal, so the audio block carries the evidence the comparator missed
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, short generic turn, neutral gold
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Dimpler (intensity: 1.92), Cheek raiser (intensity: 1.50), Upper lip raiser (intensity: 1.31), Chin raiser (intensity: 1.21), Lid tightener (intensity: 1.20), Lip corner puller (intensity: 1.02)*

### MEL-147  ·  gold `neutral`  ·  dialogue 1361, utterance 0

> **Joey:** “Hey.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral/surprise` | 4/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: short generic turn, neutral gold
- Audio cue: *- high-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lip stretcher (intensity: 3.66), Upper lip raiser (intensity: 2.11), Chin raiser (intensity: 2.10), Lip corner depressor (intensity: 1.38), Cheek raiser (intensity: 0.87)*

### MEL-148  ·  gold `neutral`  ·  dialogue 1415, utterance 14

> **Monica:** “So what did you do today Pete?”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `surprise` | no, 0/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `neutral` | yes, 5/5 seeds |

**Why ProCL wins:**
- *(R6)* the frozen encoder with an MLP head alone gets this wrong, so the case needs the LoRA-adapted space and the prototypes rebuilt in it

- Pattern: emotional continuation, neutral gold
- Audio cue: *- high-pitched, stable speech with moderate energy, shaky voice, slightly rough tone, and moderate background noise.*
- Visual cue: *- Lid tightener (intensity: 2.35), Chin raiser (intensity: 2.06), Lip stretcher (intensity: 0.90)*

### MEL-149  ·  gold `neutral`  ·  dialogue 1416, utterance 0

> **Ross:** “Hi.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R4)* the prosody descriptor sits closer to neutral than to joy on arousal, so the audio block carries the evidence the comparator missed
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: short generic turn, neutral gold
- Audio cue: *- low-pitched, stable speech with low energy, stable voice, clear tone, and minimal background noise.*
- Visual cue: *- Lid tightener (intensity: 2.86), Jaw drop (intensity: 2.28), Inner brow raiser (intensity: 1.11)*

### MEL-150  ·  gold `neutral`  ·  dialogue 1429, utterance 0

> **Chandler:** “Hey.”

| system | prediction | correct |
|---|---|---|
| **ProCL (ours)** | `neutral` | yes, 5/5 seeds |
| frozen | `neutral` | yes, 5/5 seeds |
| generative | `neutral` | yes, 5/5 seeds |
| spcl | `neutral` | yes, 5/5 seeds |
| emoberta | `joy` | no, 0/5 seeds |

**Why ProCL wins:**
- *(R9)* EmoBERTa - published discriminative baseline reproduced per utterance on this split - also get this wrong on every seed, so the case is not merely hard for generative decoding

- Pattern: short generic turn, neutral gold
- Audio cue: *- low-pitched, stable speech with moderate energy, stable voice, clear tone, and moderate background noise.*
- Visual cue: *- Upper lip raiser (intensity: 2.14), Lip stretcher (intensity: 1.95), Lips part (intensity: 1.67), Chin raiser (intensity: 1.56), Lid tightener (intensity: 1.33)*
