import argparse, json, os, re, sys
sys.path.insert(0, "src")
from common.prompt import parse_prompt_sample
FLAGS = ["include_conversation_context","include_target_speaker","include_speaker_description",
         "include_explicit_emotion","include_implicit_emotion","include_visual_description",
         "include_audio_description","include_llm_aud_vis_desc",
         "include_semantic_contrastive_cues","include_reference_similar_emotions"]
ns = argparse.Namespace(**{k: False for k in FLAGS}); ns.include_conversation_context = True
_LIB = "data/Emotion_Retrieval_Library.json"
if not os.path.exists(_LIB):
    sys.exit(f"""
{_LIB} is not in this repository.

The retrieval library is 305 MB, over GitHub's 100 MB per-file limit, so it is
rebuilt rather than shipped:

    python scripts/build_retrieval_library.py

It is derived entirely from the training splits plus the PRC-Emo utterances in
sentence_label_data_with_emotion.json, both of which are here, so the rebuild
needs no additional data beyond the prompt files for your dataset.
""")
lib = json.load(open(_LIB))
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(s).lower())).strip()
libset = {}
for e in lib:
    libset.setdefault(norm(e["text"]), []).append(e)
for ds in ["iemocap", "meld"]:
    utts = [parse_prompt_sample(json.loads(l), ns).target_utterance
            for l in open(f"data/{ds}.test.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl")]
    m = [(u, libset[norm(u)]) for u in utts if norm(u) in libset]
    print(f"\n=== {ds}: {len(m)}/{len(utts)} exact matches ===")
    for lo, hi, lbl in [(0,3,"<=3 words"),(4,6,"4-6"),(7,10,"7-10"),(11,10**6,">10 words")]:
        sub=[x for x in m if lo <= len(x[0].split()) <= hi]
        allsub=[u for u in utts if lo <= len(u.split()) <= hi]
        print(f"   {lbl:10s} matched {len(sub):4d} / {len(allsub):5d} test utts ({100*len(sub)/max(len(allsub),1):5.1f}%)")
    longm=[x for x in m if len(x[0].split())>10]
    print(f"   distinctive (>10 words) matches: {len(longm)}")
    for u,es in longm[:3]:
        print(f"      test: {u[:95]!r}")
        print(f"        lib dataset(s): {sorted({e['dataset'] for e in es})}")
