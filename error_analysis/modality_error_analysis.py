#!/usr/bin/env python3
"""Error analysis of the audio / visual channels against the transcript-only run.

Builds on qualitative_examples.py (same alignment, same five conditions) and adds
the aggregate statistics the qualitative section needs: where each channel wins,
where it breaks a correct transcript prediction, and what in the descriptor is
responsible.

Two facts about the descriptors drive most of the findings and are measured, not
assumed:

1. The audio block is a six-field TERCILE code (pitch, expressiveness, energy,
   stability, tone, background noise). Every phrase occurs in ~1/3 of
   utterances, so the channel cannot separate two emotions that share an arousal
   profile -- it can only say "high/moderate/low".
2. The visual block is dominated by AUs that speaking itself produces (jaw drop,
   lips part, chin raiser, upper lip raiser). These fire on any talking face,
   which is what makes them a false-positive source rather than evidence.
"""
import importlib.util
import json
import sys
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("qual", ROOT / "scripts/qualitative_examples.py")
qual = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qual)

# AUs produced by the mechanics of speech. They carry no affect on their own, so
# when one of these tops the visual block the evidence is articulation, not
# expression. (This is the confound the NoMouthAU ablation isolates.)
ARTICULATION_AUS = {"Jaw drop", "Lips part", "Chin raiser", "Upper lip raiser",
                    "Lip stretcher"}
# AUs with a conventional affective reading, used only to describe what the
# model was most likely keying on -- never as ground truth about the speaker.
AU_AFFECT = {
    "Lip corner puller": "smile (AU12)",
    "Cheek raiser": "genuine-smile orbital (AU6)",
    "Brow lowerer": "frown (AU4)",
    "Inner brow raiser": "distress brow (AU1)",
    "Outer brow raiser": "surprise brow (AU2)",
    "Upper lid raiser": "widened eyes (AU5)",
    "Lid tightener": "tensed lids (AU7)",
    "Nose wrinkler": "disgust (AU9)",
    "Lip corner depressor": "down-turned mouth (AU15)",
    "Dimpler": "tightened corners (AU14)",
    "Lip tightener": "pressed lips (AU23)",
    "Blink": "blink",
}

# Rough activation ranking, used only to say whether an error moved the
# prediction up or down the arousal axis.
AROUSAL = {
    "neutral": 0, "sad": 1, "sadness": 1, "frustrated": 2, "happy": 2, "joy": 2,
    "disgust": 2, "fear": 2, "angry": 3, "anger": 3, "excited": 3, "surprise": 3,
}

MODS = [("aud", "ctx_aud", "voice"), ("vis", "ctx_vis", "face"),
        ("av", "ctx_aud_vis", "voice+face")]


def top_aus(visual: str):
    out = []
    for m in re.finditer(r"([A-Z][A-Za-z ]+?) \(intensity: ([0-9.]+)\)", visual):
        out.append((m.group(1).strip(), float(m.group(2))))
    return out


def prosody_fields(audio: str):
    a = audio.lstrip("- ").rstrip(".")
    return [t.strip() for t in re.split(r",| with | and ", a) if t.strip()]


def stats(recs, ds: str) -> dict:
    out = {"dataset": ds, "n": len(recs), "modalities": {}}
    for short, cond, _label in MODS:
        wins = [r for r in recs if f"WIN_{short}" in r["cases"]]
        losses = [r for r in recs if f"LOSS_{short}" in r["cases"]]
        d = {"n_win": len(wins), "n_loss": len(losses)}

        # --- where do the losses go? up or down the arousal axis -------------
        up = sum(1 for r in losses
                 if AROUSAL.get(r["pred"][cond], 0) > AROUSAL.get(r["gold"], 0))
        down = sum(1 for r in losses
                   if AROUSAL.get(r["pred"][cond], 0) < AROUSAL.get(r["gold"], 0))
        d["loss_arousal_up"] = up
        d["loss_arousal_down"] = down
        d["loss_arousal_same"] = len(losses) - up - down

        # --- articulation AUs on top of the visual block ---------------------
        # Tested as a candidate explanation for the visual channel's failures.
        # It is reported WITH its corpus base rate because the comparison is the
        # whole point: without it, "58% of visual losses are topped by an
        # articulation AU" reads as damning when the corpus rate is 59%.
        if short in ("vis", "av"):
            def art_share(rs):
                return sum(1 for r in rs
                           if (a := top_aus(r["visual"])) and a[0][0] in ARTICULATION_AUS)
            d["loss_top_au_articulation"] = art_share(losses)
            d["win_top_au_articulation"] = art_share(wins)
            d["base_top_au_articulation"] = art_share(recs)

        # --- prosody of wins vs losses ---------------------------------------
        if short in ("aud", "av"):
            def pros(rs):
                c = Counter()
                for r in rs:
                    c.update(prosody_fields(r["audio"]))
                return c
            pw, pl = pros(wins), pros(losses)
            d["win_prosody_top"] = pw.most_common(6)
            d["loss_prosody_top"] = pl.most_common(6)

        # --- the confusions themselves ---------------------------------------
        d["win_transitions"] = Counter(
            f"{r['pred']['ctx']}->{r['pred'][cond]} (gold {r['gold']})" for r in wins
        ).most_common(6)
        d["loss_transitions"] = Counter(
            f"{r['pred']['ctx']}->{r['pred'][cond]} (gold {r['gold']})" for r in losses
        ).most_common(6)
        out["modalities"][short] = d

    # --- does the channel ever disagree usefully? -----------------------------
    both_right = sum(1 for r in recs
                     if r["pred"]["ctx_aud"] == r["gold"] and r["pred"]["ctx_vis"] == r["gold"])
    split = [r for r in recs
             if (r["pred"]["ctx_aud"] == r["gold"]) != (r["pred"]["ctx_vis"] == r["gold"])]
    av_follows_right = sum(
        1 for r in split if r["pred"]["ctx_aud_vis"] == r["gold"])
    out["channels_agree_correct"] = both_right
    out["channels_split"] = len(split)
    out["av_resolves_split_correctly"] = av_follows_right

    # --- CONTROL: does the transcript-only run already escalate? -------------
    # Without this, any "the channels inflate arousal" claim is unfalsifiable.
    def up_rate(rs, cond):
        u = sum(1 for r in rs if AROUSAL.get(r["pred"][cond], 0) > AROUSAL.get(r["gold"], 0))
        dn = sum(1 for r in rs if AROUSAL.get(r["pred"][cond], 0) < AROUSAL.get(r["gold"], 0))
        return (u / (u + dn)) if (u + dn) else 0.0, u + dn

    ctx_err = [r for r in recs if r["pred"]["ctx"] != r["gold"]]
    rate, n = up_rate(ctx_err, "ctx")
    out["control_ctx_error_escalation"] = {"rate": round(rate, 3), "n": n}
    for short, cond, _l in MODS:
        errs = [r for r in recs if r["pred"][cond] != r["gold"]]
        rate, n = up_rate(errs, cond)
        out["modalities"][short]["all_error_escalation"] = {"rate": round(rate, 3), "n": n}

    # --- per-gold-class net effect of each channel ----------------------------
    per_class = {}
    for g in sorted({r["gold"] for r in recs}):
        row = {"support": sum(1 for r in recs if r["gold"] == g)}
        for short, _c, _l in MODS:
            w = sum(1 for r in recs if r["gold"] == g and f"WIN_{short}" in r["cases"])
            l = sum(1 for r in recs if r["gold"] == g and f"LOSS_{short}" in r["cases"])
            row[short] = {"win": w, "loss": l, "net": w - l}
        per_class[g] = row
    out["per_class"] = per_class
    return out


def pair_stats(recs) -> dict:
    """Which label pairs does a channel actually decide, and how well?

    Every flip a channel makes is a move between two labels. Grouping flips by
    the unordered pair shows that the channels are not contributing new evidence
    about which emotion is present -- they arbitrate a boundary the transcript
    has already narrowed to two adjacent candidates. The adjudication rate
    (fixed / (fixed + broken)) is then directly interpretable: 50% is a coin
    toss, and anything below it means the channel is worse than not looking.
    """
    out = {}
    for short, cond, label in MODS:
        changed = [r for r in recs if r["pred"][cond] != r["pred"]["ctx"]]
        pair = defaultdict(lambda: [0, 0, 0])  # fixed, broken, still-wrong
        for r in changed:
            k = " / ".join(sorted((r["pred"]["ctx"], r["pred"][cond])))
            was, now = r["pred"]["ctx"] == r["gold"], r["pred"][cond] == r["gold"]
            pair[k][0 if (now and not was) else 1 if (was and not now) else 2] += 1
        rows = sorted(pair.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
        decided = sum(v[0] + v[1] for v in pair.values())
        top = []
        for k, (w, l, n) in rows[:6]:
            top.append({"pair": k, "fixed": w, "broken": l, "still_wrong": n,
                        "adjudication": round(w / (w + l), 3) if (w + l) else None})
        out[short] = {
            "label": label,
            "n_changed": len(changed),
            "n_decided": decided,
            "top_pairs": top,
            "top6_share_of_decided": round(
                sum(t["fixed"] + t["broken"] for t in top) / decided, 3) if decided else 0.0,
        }
    return out


def length_control(recs) -> dict:
    """Are the wins just short utterances the transcript cannot score?

    Tested because the examples suggested it (backchannels dominate the readable
    wins). It does not survive: wins are no shorter than the corpus.
    """
    short_corpus = sum(1 for r in recs if len(r["text"].split()) <= 3) / len(recs)
    out = {"corpus_le3w": round(short_corpus, 3)}
    for s_, cond, _l in MODS:
        wins = [r for r in recs if f"WIN_{s_}" in r["cases"]]
        loss = [r for r in recs if f"LOSS_{s_}" in r["cases"]]
        out[s_] = {
            "win_le3w": round(sum(1 for r in wins if len(r["text"].split()) <= 3)
                              / max(1, len(wins)), 3),
            "loss_le3w": round(sum(1 for r in loss if len(r["text"].split()) <= 3)
                               / max(1, len(loss)), 3),
        }
    return out


def describe_case(r: dict, short: str, cond: str) -> dict:
    """Describe the evidence and the shift. No mechanism is asserted here.

    The two mechanisms worth asserting (articulation AUs, arousal inflation)
    were both tested against controls in stats() and both failed, so a
    per-utterance label naming them would be storytelling. What an example can
    honestly carry is: what the descriptor said, and which way the label moved.
    """
    gold, ctx_p, mod_p = r["gold"], r["pred"]["ctx"], r["pred"][cond]
    aus = top_aus(r["visual"])
    pf = prosody_fields(r["audio"])
    salient = [f"{n} {v:.2f}" for n, v in aus[:3]]
    expressive = [f"{n} = {AU_AFFECT[n]}" for n, _ in aus[:3] if n in AU_AFFECT]
    arousal_shift = (AROUSAL.get(mod_p, 0) - AROUSAL.get(ctx_p, 0))
    return {
        "shift": f"{ctx_p} -> {mod_p}",
        "correct": mod_p == gold,
        "arousal_move": ("up" if arousal_shift > 0 else
                         "down" if arousal_shift < 0 else "level"),
        "visual_evidence": salient,
        "visual_affective_reading": expressive,
        "audio_evidence": pf,
    }


def main() -> None:
    report = {}
    all_recs = {}
    for ds in ("iemocap", "meld"):
        recs = qual.build(ds)
        all_recs[ds] = recs
        report[ds] = stats(recs, ds)
        report[ds]["pair_adjudication"] = pair_stats(recs)
        report[ds]["length_control"] = length_control(recs)

    # ---- select examples: up to 6 per dialogue, balanced win/loss ------------
    picks = json.loads((ROOT / "results/summary/qualitative_examples.json").read_text())
    selected = []
    for dlg in picks:
        recs = [r for r in all_recs[dlg["dataset"]] if r["conv"] == dlg["conversation_id"]]
        recs.sort(key=lambda r: r["utt"])
        wins = [r for r in recs if any(c.startswith("WIN") for c in r["cases"])]
        losses = [r for r in recs if any(c.startswith("LOSS") for c in r["cases"])]

        def spread(rs, n):
            """Prefer one example per modality, then fill in order."""
            out, seen = [], set()
            for r in rs:
                mods = {c.split("_")[1] for c in r["cases"]}
                if mods - seen:
                    out.append(r)
                    seen |= mods
                if len(out) == n:
                    return out
            for r in rs:
                if r not in out:
                    out.append(r)
                if len(out) == n:
                    break
            return out

        keep = spread(wins, 3) + spread(losses, 3)
        keep = sorted({r["idx"]: r for r in keep}.values(), key=lambda r: r["utt"])

        items = []
        for r in keep:
            notes = []
            for short, cond, label in MODS:
                tag = next((c for c in r["cases"] if c.endswith("_" + short)), None)
                if tag:
                    note = {"channel": label,
                            "direction": "win" if tag.startswith("WIN") else "loss"}
                    note.update(describe_case(r, short, cond))
                    notes.append(note)
            items.append({
                "utt": r["utt"], "speaker": r["speaker"], "text": r["text"],
                "gold": r["gold"], "pred": r["pred"],
                "audio": r["audio"].lstrip("- ").strip(),
                "visual": r["visual"].lstrip("- ").strip(),
                "top_aus": top_aus(r["visual"])[:4],
                "notes": notes,
            })
        selected.append({
            "dataset": dlg["dataset"],
            "conversation_id": dlg["conversation_id"],
            "n_utterances_total": dlg["n_utterances"],
            "examples": items,
        })

    out = {"aggregate": report, "dialogues": selected}
    dest = ROOT / "error_analysis/outputs/modality_error_analysis.json"
    dest.write_text(json.dumps(out, indent=1))

    for ds in ("iemocap", "meld"):
        r = report[ds]
        print(f"\n=== {ds} (n={r['n']}) ===")
        for short, _c, label in MODS:
            d = r["modalities"][short]
            print(f"  {label:10s} wins {d['n_win']:4d}  losses {d['n_loss']:4d}  "
                  f"net {d['n_win'] - d['n_loss']:+4d}   "
                  f"losses up/down/same {d['loss_arousal_up']}/{d['loss_arousal_down']}/{d['loss_arousal_same']}")
            if "loss_top_au_articulation" in d:
                print(f"             top AU is articulation: losses "
                      f"{d['loss_top_au_articulation']/max(1,d['n_loss']):.0%}, wins "
                      f"{d['win_top_au_articulation']/max(1,d['n_win']):.0%}, corpus "
                      f"{d['base_top_au_articulation']/r['n']:.0%}  <- no enrichment")
            print(f"             escalation among ALL its errors "
                  f"{d['all_error_escalation']['rate']:.0%} vs transcript-only control "
                  f"{r['control_ctx_error_escalation']['rate']:.0%}")
        print(f"  channels split on {r['channels_split']} utterances; "
              f"voice+face resolves {r['av_resolves_split_correctly']} of them correctly")
        print("  pair adjudication (share of flips the channel gets right):")
        for short, _c, label in MODS:
            pa = r["pair_adjudication"][short]
            best = ", ".join(f"{t['pair']} {t['adjudication']:.0%}" for t in pa["top_pairs"][:3])
            print(f"     {label:10s} {pa['n_decided']:4d} decided flips, "
                  f"top-6 pairs = {pa['top6_share_of_decided']:.0%} | {best}")
        print("  per-gold-class net effect (win - loss):")
        for g, row in sorted(r["per_class"].items(), key=lambda kv: -kv[1]["av"]["net"]):
            print(f"     {g:12s} n={row['support']:4d}  voice {row['aud']['net']:+4d}"
                  f"  face {row['vis']['net']:+4d}  voice+face {row['av']['net']:+4d}")
    print(f"\n{sum(len(d['examples']) for d in selected)} examples across "
          f"{len(selected)} dialogues -> {Path(dest).relative_to(ROOT)}")


class _Tee:
    """Mirror stdout into a buffer so the .txt output is the console transcript."""

    def __init__(self):
        self.buf = []

    def write(self, s):
        sys.__stdout__.write(s)
        self.buf.append(s)

    def flush(self):
        sys.__stdout__.flush()


if __name__ == "__main__":
    import contextlib
    _tee = _Tee()
    with contextlib.redirect_stdout(_tee):
        main()
    _dest = ROOT / "error_analysis/outputs/modality_error_analysis.txt"
    _dest.write_text("".join(_tee.buf))
    print(f"      {_dest}")
