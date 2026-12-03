"""Does the retrieval repository contain test utterances or near-duplicates?

The retrieved demonstrations come from a library built over the training splits
plus PRC-Emo's generated utterances. This checks directly that no validation or
test utterance, and no near-duplicate of one, can be retrieved into a prompt.
"""
import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, "src")
os.environ["HF_HUB_OFFLINE"] = "1"
from common.prompt import parse_prompt_sample
from sentence_transformers import SentenceTransformer

FLAGS = ["include_conversation_context","include_target_speaker","include_speaker_description",
         "include_explicit_emotion","include_implicit_emotion","include_visual_description",
         "include_audio_description","include_llm_aud_vis_desc",
         "include_semantic_contrastive_cues","include_reference_similar_emotions"]
ns = argparse.Namespace(**{k: False for k in FLAGS})
ns.include_conversation_context = True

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
lib_vec = np.asarray([e["vector"] for e in lib], dtype=np.float32)
lib_vec /= (np.linalg.norm(lib_vec, axis=1, keepdims=True) + 1e-12)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(s).lower())).strip()
lib_norm = {}
for i, e in enumerate(lib):
    lib_norm.setdefault(norm(e["text"]), []).append(i)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
print(f"library: {len(lib)} entries | by dataset: "
      f"{ {d: sum(1 for e in lib if e['dataset']==d) for d in {'iemocap','meld','my_data'}} }\n")

for ds in ["iemocap", "meld"]:
    for split in ["test", "train"]:
        f = f"data/{ds}.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl"
        utts = []
        for line in open(f):
            s = parse_prompt_sample(json.loads(line), ns)
            if s is not None:
                utts.append(s.target_utterance)
        exact = sum(1 for u in utts if norm(u) in lib_norm)
        emb = model.encode(utts, batch_size=256, show_progress_bar=False,
                           convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        best = np.zeros(len(emb), dtype=np.float32)
        for i in range(0, len(emb), 512):
            best[i:i+512] = (emb[i:i+512] @ lib_vec.T).max(axis=1)
        print(f"{ds:8s} {split:5s} n={len(utts):5d} | exact matches={exact:5d} ({100*exact/len(utts):5.1f}%) "
              f"| cos>=0.95: {(best>=0.95).sum():5d} ({100*(best>=0.95).mean():5.1f}%) "
              f"| cos>=0.90: {(best>=0.90).sum():5d} | median max-cos={np.median(best):.3f}")
