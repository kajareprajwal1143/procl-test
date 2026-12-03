"""Derive audio-only / visual-only generative prompt files from the A/V prompts.

Deleting one cue section from the existing *_Aud_Vis.jsonl keeps the retrieval
demonstrations, speaker descriptions and emotion interpretations byte-identical
across the modality ablation, which regeneration would not. The transform is
validated against MELD, where the real _Aud and _Vis files already exist.
"""
import json, re, sys
from pathlib import Path

BOUND = r"\n### (?=You are|Given the following|Visual Expressions|Audio Characteristics|Audio and Visual|Given the characteristic|Given the speaker|Semantic Contrastive|Reference Similar|Available emotion)"

VIS_DEF = "*Visual Expressions* refer to the non-verbal and facial cues displayed by the speaker, such as eye, eyebrow, cheek, lips and mouth movements. These expressions often correlate with and can reinforce the emotional state being conveyed."
AUD_DEF = "*Audio Descriptions* refer to prosodic features of the speaker's utterance, including pitch, variability, energy, voice stability, tone quality, and background noise. These acoustic characteristics provide additional cues about the speaker's emotional state and delivery style."

SPEC = {
    "Aud": {"drop_header": "Visual Expressions", "drop_def": VIS_DEF},
    "Vis": {"drop_header": "Audio Characteristics", "drop_def": AUD_DEF},
}


def transform(system_text: str, which: str) -> str:
    spec = SPEC[which]
    parts = re.split(BOUND, system_text)
    parts = [p for p in parts if not p.startswith(spec["drop_header"])]
    out = "\n### ".join(parts)
    lines = [ln for ln in out.split("\n") if ln.strip() != spec["drop_def"]]
    return "\n".join(lines)


def _norm(text: str) -> str:
    """Normalise typographic quotes and trailing space.

    The shipped MELD _Vis files were generated from a template revision that used
    curly apostrophes and double-quote utterance delimiters; _Aud and _Aud_Vis used
    straight apostrophes and single-quote delimiters. That cosmetic drift is
    unrelated to the modality ablation, so it is normalised before comparing.
    """
    for ch in ["\u2019", "\u2018", "\u201c", "\u201d", "'"]:
        text = text.replace(ch, '"')
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def convert(src: Path, dst: Path, which: str) -> int:
    n = 0
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            rec = json.loads(line)
            rec["messages"][0]["content"] = transform(rec["messages"][0]["content"], which)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def validate_against_meld(data_dir: Path) -> bool:
    ok = True
    for split in ["train", "valid", "test"]:
        av = data_dir / f"meld.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl"
        for which in ["Aud", "Vis"]:
            ref = data_dir / f"meld.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_{which}.jsonl"
            if not ref.exists():
                print(f"  [skip] no reference {ref.name}")
                continue
            mismatches = 0
            total = 0
            with open(av) as fa, open(ref) as fr:
                for la, lr in zip(fa, fr):
                    total += 1
                    got = transform(json.loads(la)["messages"][0]["content"], which)
                    want = json.loads(lr)["messages"][0]["content"]
                    if _norm(got) != _norm(want):
                        mismatches += 1
            status = "OK" if mismatches == 0 else f"MISMATCH {mismatches}/{total}"
            print(f"  meld.{split} -> {which}: {status} ({total} records)")
            ok = ok and mismatches == 0
    return ok


if __name__ == "__main__":
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    print("Validating transform against MELD reference files:")
    ok = validate_against_meld(data_dir)
    print("validation:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)
    out_dir = Path("data_derived")
    out_dir.mkdir(exist_ok=True)
    print("\nDeriving IEMOCAP variants:")
    for split in ["train", "valid", "test"]:
        src = data_dir / f"iemocap.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl"
        for which in ["Aud", "Vis"]:
            dst = out_dir / f"iemocap.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_{which}.jsonl"
            n = convert(src, dst, which)
            print(f"  wrote {dst} ({n} records)")
