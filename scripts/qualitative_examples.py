#!/usr/bin/env python3
"""Mine the modality ablation for qualitative / error-analysis examples.

The five ProCL input conditions (target, ctx, ctx_aud, ctx_vis, ctx_aud_vis) are
trained on the SAME test file and differ only in which blocks the prompt builder
emits, so their prediction lists are index-aligned and a per-utterance diff is
exact rather than approximate.

"Transcript-only" throughout means ctx: transcript plus conversational context,
with no audio or visual block. That is the controlled comparison -- every
modality condition also carries the context, so a ctx -> ctx_aud difference
isolates the voice channel and nothing else. (The target condition, a bare
utterance with no context at all, is reported alongside for reference.)
"""
import importlib.util
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_w = importlib.util.spec_from_file_location(
    "withheld_inputs", ROOT / "scripts/withheld_inputs.py")
withheld = importlib.util.module_from_spec(_w); _w.loader.exec_module(withheld)
CONDS = ["target", "ctx", "ctx_aud", "ctx_vis", "ctx_aud_vis"]
SEED = 42
VARIANT = "adapted_proto"

SEC_CTX = "### Given the following conversation as a context"
SEC_VIS = "### Visual Expressions of the speaker present in this utterance:"
SEC_AUD = "### Audio Characteristics of the speaker present in this utterance:"
SEC_SPK = "### Given the characteristic of this speaker:"
SEC_EXP = "### Given the speaker's Explicit Emotion Interpretation"

UTT_RE = re.compile(r'label of (.+?) in the utterance "(.*)"\.\s*$', re.S)


def section(content: str, start: str, *stops: str) -> str:
    i = content.find(start)
    if i < 0:
        return ""
    i += len(start)
    end = len(content)
    for s in stops:
        j = content.find(s, i)
        if 0 <= j < end:
            end = j
    return content[i:end].strip()


def parse_row(row: dict) -> dict:
    sys_msg = row["messages"][0]["content"]
    user_msg = row["messages"][1]["content"]
    gold = row["messages"][2]["content"].strip()
    m = UTT_RE.search(user_msg.strip())
    speaker, text = (m.group(1).strip(), m.group(2).strip()) if m else ("?", "?")
    return {
        "speaker": speaker,
        "text": text,
        "gold": gold,
        "context": section(sys_msg, SEC_CTX, SEC_VIS, SEC_AUD, SEC_SPK, SEC_EXP),
        "visual": section(sys_msg, SEC_VIS, SEC_AUD, SEC_SPK, SEC_EXP),
        "audio": section(sys_msg, SEC_AUD, SEC_SPK, SEC_EXP),
        "difficulty": row.get("difficulty"),
    }


def norm(s: str) -> str:
    """Fold the CP1252 punctuation MELD ships so ids can be matched to prompts."""
    for a, b in [("\u0092", "'"), ("\u0091", "'"), ("\u0093", '"'), ("\u0094", '"'),
                 ("\u0096", "-"), ("\u0085", "..."), ("’", "'")]:
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip().lower()


def load_dataset(ds: str):
    f = withheld.require(
        ROOT / f"data/{ds}.test.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl",
        "qualitative/outputs/ and error_analysis/outputs/", ROOT)
    rows = [json.loads(l) for l in f.open()]
    recs = []
    for i, r in enumerate(rows):
        rec = parse_row(r)
        rec["idx"] = i
        if ds == "iemocap":
            rec["conv"] = r.get("conversation_id", f"row{i}")
            rec["utt"] = r.get("utterance_id", i)
        recs.append(rec)

    if ds == "meld":
        # MELD's jsonl carries no ids; rebuild them from the source dialogue file
        # and verify every one against the utterance quoted in the prompt, so a
        # mis-assembled id can never silently reach the write-up.
        src = json.loads((ROOT / "data/meld.test.json").read_text())
        flat = [(did, k, s) for did, d in src.items()
                for k, s in enumerate(d["sentences"])]
        if len(flat) != len(recs):
            sys.exit(f"MELD: {len(flat)} source utterances vs {len(recs)} prompts")
        bad = 0
        for rec, (did, k, s) in zip(recs, flat):
            rec["conv"], rec["utt"] = did, k
            if norm(s) != norm(rec["text"]):
                bad += 1
        if bad > len(recs) * 0.02:
            sys.exit(f"MELD id alignment failed on {bad}/{len(recs)} utterances")
        print(f"  meld id check: {len(recs) - bad}/{len(recs)} exact text matches")
    return recs


def load_preds(ds: str):
    """Predictions and references are label INDICES; map them back through the
    run's own label list so a reordering between runs could not pass unnoticed."""
    preds, refs, labels = {}, None, None
    for c in CONDS:
        p = ROOT / f"results/procl/procl__{ds}__{VARIANT}__{c}__seed{SEED}.json"
        if not p.exists():
            sys.exit(f"missing {p}")
        d = json.loads(p.read_text())
        if labels is None:
            labels = d["labels"]
        elif labels != d["labels"]:
            sys.exit(f"{ds}: label order differs for {c}")
        preds[c] = [labels[i] for i in d["predictions"]]
        ref = [labels[i] for i in d["references"]]
        if refs is None:
            refs = ref
        elif refs != ref:
            sys.exit(f"{ds}: reference order differs for {c}; conditions not aligned")
    return preds, refs


CASES = ["WIN_aud", "WIN_vis", "WIN_av", "LOSS_aud", "LOSS_vis", "LOSS_av"]


def classify(p: dict, gold: str):
    t = p["ctx"] == gold
    out = []
    for name, cond in [("aud", "ctx_aud"), ("vis", "ctx_vis"), ("av", "ctx_aud_vis")]:
        ok = p[cond] == gold
        if ok and not t:
            out.append("WIN_" + name)
        elif t and not ok:
            out.append("LOSS_" + name)
    return out


def build(ds: str):
    recs = load_dataset(ds)
    preds, refs = load_preds(ds)
    for i, rec in enumerate(recs):
        rec["dataset"] = ds
        rec["pred"] = {c: preds[c][i] for c in CONDS}
        if refs[i] != rec["gold"]:
            # the reference list is the ground truth the run scored against;
            # if it disagrees with the prompt's answer the alignment is wrong
            sys.exit(f"{ds} row {i}: gold '{rec['gold']}' vs reference '{refs[i]}'")
        rec["cases"] = classify(rec["pred"], rec["gold"])
    return recs


def main() -> None:
    all_recs = {}
    for ds in ("iemocap", "meld"):
        print(f"\n=== {ds} ===")
        recs = build(ds)
        all_recs[ds] = recs
        tally = Counter(c for r in recs for c in r["cases"])
        print(f"  utterances: {len(recs)}")
        for c in CASES:
            print(f"    {c:9s} {tally[c]:4d}")

    # --- dialogue selection -------------------------------------------------
    # A useful dialogue shows both directions: a modality rescuing an utterance
    # the transcript got wrong AND a modality breaking one it got right. Rank by
    # the number of distinct case types present, then by total interesting
    # utterances, and keep dialogues short enough to print in full.
    picks = {}
    for ds, recs in all_recs.items():
        by_conv = defaultdict(list)
        for r in recs:
            by_conv[r["conv"]].append(r)
        scored = []
        for conv, rs in by_conv.items():
            types = {c for r in rs for c in r["cases"]}
            wins = {t for t in types if t.startswith("WIN")}
            losses = {t for t in types if t.startswith("LOSS")}
            if not (wins and losses):
                continue  # must contain both directions
            n_int = sum(1 for r in rs if r["cases"])
            scored.append((len(types), len(wins), len(losses), n_int, -len(rs), conv))
        scored.sort(reverse=True)
        picks[ds] = [s[-1] for s in scored]
        print(f"\n{ds}: {len(scored)} dialogues contain both a win and a loss")

    # How many dialogues to print in full, as "<iemocap>,<meld>"; 0 means every
    # dialogue that contains both a win and a loss. The default prints all of
    # MELD (CC BY 4.0) and ten IEMOCAP dialogues -- uncapping IEMOCAP would
    # reproduce essentially its whole test split, which its licence forbids.
    _spec = os.environ.get("PROCL_EXAMPLE_DIALOGUES", "10,0").split(",")
    _lim = [int(x) for x in (_spec * 2)[:2]]
    n_iem, n_meld = [(None if x == 0 else x) for x in _lim]
    chosen = [("iemocap", c) for c in picks["iemocap"][:n_iem]]
    chosen += [("meld", c) for c in picks["meld"][:n_meld]]

    out = []
    for ds, conv in chosen:
        rs = [r for r in all_recs[ds] if r["conv"] == conv]
        rs.sort(key=lambda r: r["utt"])
        out.append({
            "dataset": ds,
            "conversation_id": conv,
            "n_utterances": len(rs),
            "case_types": sorted({c for r in rs for c in r["cases"]}),
            "utterances": [
                {k: r[k] for k in ("utt", "speaker", "text", "gold", "pred",
                                   "cases", "audio", "visual", "difficulty")}
                for r in rs
            ],
            "context_opening": rs[0]["context"][:400] if rs else "",
        })

    dest = ROOT / "results/summary/qualitative_examples.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest.relative_to(ROOT)} ({len(out)} dialogues, "
          f"{sum(d['n_utterances'] for d in out)} utterances)")


if __name__ == "__main__":
    main()
