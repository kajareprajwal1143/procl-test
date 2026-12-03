import json,re,glob,hashlib,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
_w = importlib.util.spec_from_file_location(
    "withheld_inputs", ROOT / "scripts/withheld_inputs.py")
withheld = importlib.util.module_from_spec(_w); _w.loader.exec_module(withheld)
# The closing-quote boundary is NOT reliable: an utterance containing its own
# double quotes shifts where a greedy capture stops, and the two prompt
# renderings disagree about how the closing quote is doubled. Capturing to the
# end of the turn and normalising afterwards removes the boundary from the key
# entirely -- that is what recovers the last of MELD's 2,610 pairs.
PAT=re.compile(r'which emotional label of (.+?) in the utterance (.*)$', re.S)
CTX='### Given the following conversation as a context'

# The source .jsonl carries CP1252 punctuation (\x92 etc.) straight from the
# MELD transcripts, while the model's tokenizer/decoder round-trips it to ASCII.
# Keys built from raw text therefore miss on ~65% of MELD utterances. Normalise
# both sides before hashing or comparing.
_PUNCT = {
    "\x91": "'", "\x92": "'", "\u2018": "'", "\u2019": "'", "\u02bc": "'",
    "\x93": '"', "\x94": '"', "\u201c": '"', "\u201d": '"',
    "\x85": "...", "\u2026": "...",
    "\x96": "-", "\x97": "-", "\u2013": "-", "\u2014": "-",
    "\xa0": " ",
}


def norm(text):
    """Punctuation- and whitespace-insensitive form used for all alignment keys."""
    for a, b in _PUNCT.items():
        text = text.replace(a, b)
    # An utterance that itself ends in a double quote ("...Chandler's?") leaves
    # PAT's greedy capture one quote shorter on one side than the other, because
    # the two prompt renderings differ in how the closing quote is doubled. That
    # cost 12 of MELD's 2,610 pairs. Double quotes carry no identifying
    # information for alignment, so drop them from the key on BOTH sides.
    text = text.replace('"', "")
    # ...and the sentence-final period that follows the quoted utterance, which
    # belongs to the prompt template rather than to the utterance.
    return " ".join(text.split()).rstrip(".").strip()


def ctxhash(text):
    """Hash ONLY the conversation-context block (identical across prompt arms)."""
    i=text.find(CTX)
    if i<0: return 'NOCTX'
    j=text.find('###', i+len(CTX))
    blk=text[i+len(CTX): j if j>0 else i+2000]
    return hashlib.md5(norm(blk).encode()).hexdigest()[:12]

def _user_turn(prompt):
    mm=re.search(r'<\|im_start\|>user\n(.*?)<\|im_end\|>', prompt, re.S)
    return mm.group(1).strip() if mm else prompt

def src_keys(ds):
    f=withheld.require(
        ROOT/f"data/{ds}.test.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl",
        "qualitative/outputs/ and error_analysis/outputs/", ROOT)
    recs=[json.loads(l) for l in open(f)]
    keys=[];gold=[]
    for r in recs:
        u=[m for m in r['messages'] if m['role']=='user'][0]['content']
        s=[m for m in r['messages'] if m['role']=='system'][0]['content']
        m=PAT.search(u.strip())
        keys.append((norm(m.group(1)),norm(m.group(2)),ctxhash(s)) if m else None)
        gold.append([m2 for m2 in r['messages'] if m2['role']=='assistant'][0]['content'].strip())
    return keys,gold

def _gen_root(root):
    """checkpoints_gen is a symlink to results/generative; fall back if it is gone."""
    p = root / "checkpoints_gen"
    return p if p.is_dir() else root / "results/generative"

def gen_aligned(run, keys, gold):
    c=sorted(glob.glob(str(_gen_root(ROOT)/f"{run}_final_full_finetune/result_test_final_full_step-*.json")))
    if not c: return None,"missing"
    det=json.load(open(c[-1]))["detail_pred"]
    idx={}
    for i,k in enumerate(keys):
        if k: idx.setdefault(k,[]).append(i)
    out=[None]*len(keys); unmatched=0
    for pred,ref,prompt in det:
        m=PAT.search(_user_turn(prompt))
        if not m: unmatched+=1; continue
        k=(norm(m.group(1)),norm(m.group(2)),ctxhash(prompt))
        slots=idx.get(k)
        if not slots: unmatched+=1; continue
        placed=False
        for j in slots:
            if out[j] is None: out[j]=(pred.strip(),ref.strip()); placed=True; break
        if not placed: unmatched+=1
    return out,f"matched {sum(1 for x in out if x)}/{len(keys)} unmatched_rows={unmatched}"
