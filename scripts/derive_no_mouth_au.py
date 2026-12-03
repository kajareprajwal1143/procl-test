#!/usr/bin/env python3
"""C3(ii): IEMOCAP prompts with speech-related mouth Action Units removed.

Motivation: the facial channel is reduced to a single peak Action Unit frame, and
the error analysis shows those peaks often capture speech articulation rather than
emotion. This builds the Action Unit variant that excludes the mouth units engaged
during speech, so the negative visual result can be tested against that confound.

What is possible here: the prompts carry the AU list inline with intensities, so the
three articulation units can be dropped exactly -- AU10 "Upper lip raiser",
AU25 "Lips part", AU26 "Jaw drop". What is NOT possible: multi-frame aggregation. The
openface artefacts hold one pre-aggregated description per utterance, with no per-frame
data, so re-aggregating would require re-running OpenFace on the raw video, which is
not on this machine. The variant is therefore mouth-unit exclusion only, and the paper
should describe it as such.

Everything outside the visual section is copied byte-for-byte.
"""
import json
import re
import sys
from pathlib import Path

MOUTH_AUS = ["Upper lip raiser", "Lips part", "Jaw drop"]  # AU10, AU25, AU26
SEC = re.compile(r"(### Visual Expressions of the speaker present in this utterance:\s*)(.*?)(?=\n###|\Z)", re.S)
ENTRY = re.compile(r"\s*([A-Za-z][A-Za-z \-]*?)\s*\(intensity:\s*([-+]?[\d.]+)\s*\)")

def filter_section(bodytext):
    entries = ENTRY.findall(bodytext)
    if not entries:
        return bodytext, 0, 0
    kept = [(n, v) for n, v in entries if n.strip() not in MOUTH_AUS]
    removed = len(entries) - len(kept)
    if not kept:
        return "- No non-mouth facial action units were detected.\n", removed, len(entries)
    prefix = "- " if bodytext.lstrip().startswith("-") else ""
    return prefix + ", ".join(f"{n} (intensity: {v})" for n, v in kept) + "\n", removed, len(entries)

def main():
    ds = "iemocap"
    base = "data/{ds}.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl"
    tot_rec = tot_rm = tot_au = emptied = nosec = 0
    for split in ["train", "valid", "test"]:
        src = Path(base.format(ds=ds, split=split))
        dst = Path(str(src).replace("_Aud_Vis.jsonl", "_Aud_Vis_NoMouthAU.jsonl"))
        out = []
        for line in src.open():
            rec = json.loads(line)
            sys_txt = rec["messages"][0]["content"]
            m = SEC.search(sys_txt)
            if not m:
                nosec += 1
                out.append(json.dumps(rec, ensure_ascii=False))
                continue
            newbody, removed, n_au = filter_section(m.group(2))
            if n_au and not (n_au - removed):
                emptied += 1
            tot_rm += removed
            tot_au += n_au
            rec["messages"][0]["content"] = sys_txt[:m.start(2)] + newbody + sys_txt[m.end(2):]
            tot_rec += 1
            out.append(json.dumps(rec, ensure_ascii=False))
        dst.write_text("\n".join(out) + "\n")
        print(f"  wrote {dst.name}  ({len(out)} records)")
    print(f"\nrecords with a visual section: {tot_rec} | without: {nosec}")
    print(f"action units: {tot_au} total, {tot_rm} removed ({100*tot_rm/max(tot_au,1):.1f}%)")
    print(f"utterances left with no non-mouth AU: {emptied}")

if __name__ == "__main__":
    main()
