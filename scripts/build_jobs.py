#!/usr/bin/env python3
"""Build the full job matrix for the multi-seed campaign.

Covers every ProCL row reported as a single run (Tables 3, 4, 5) plus the
generative rows of Table 2, on IEMOCAP and MELD: 46 configurations.

Seeds default to 42, the seed the paper reports, and are overridable with
--seeds. Results that already exist are seeded into the tree so run_queue.py
skips them and only the missing seeds execute, so widening the campaign is
--seeds 42 43 44 45 46 with no other change.
"""
import argparse
import json
import os
import sys
from pathlib import Path

SEEDS = [42]           # the seed the paper reports; --seeds takes more
DATASETS = ["iemocap", "meld"]
ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- ProCL ----
# Input compositions. Keys match the paper's Table 3 / Table 5 row names.
INPUTS = {
    "target":      [],
    "ctx":         ["--include_conversation_context"],
    "ctx_vis":     ["--include_conversation_context", "--include_visual_description"],
    "ctx_aud":     ["--include_conversation_context", "--include_audio_description"],
    "ctx_aud_vis": ["--include_conversation_context", "--include_audio_description",
                    "--include_visual_description"],
}

# Learning-component settings. Keys match Table 5's left axis.
LEARNING = {
    # 4.4M trainable: frozen encoder, EmotionMLP head only
    "frozen_head":   [],
    # 4.4M trainable: frozen encoder + prototype memory and fusion gate
    "frozen_proto":  ["--prototype_learning"],
    # 15M trainable: LoRA-adapted encoder with SupCon + class-balanced memory bank
    "adapted":       ["--lora_contrastive_finetune", "--use_memory_bank_supcon",
                      "--lora_target_modules", "q_proj,k_proj,v_proj,o_proj"],
    # 15M trainable: adaptation + prototypes (the headline ProCL configuration)
    "adapted_proto": ["--lora_contrastive_finetune", "--use_memory_bank_supcon",
                      "--lora_target_modules", "q_proj,k_proj,v_proj,o_proj",
                      "--prototype_learning"],
}

# (learning, input) pairs that appear in the paper.
PROCL_CELLS = (
    # Table 3 frozen rows + Table 5 learning axis anchor
    [("frozen_head", i) for i in INPUTS]
    # Table 5 learning axis, input fixed to context + audio + visual
    + [("frozen_proto", "ctx_aud_vis"), ("adapted", "ctx_aud_vis")]
    # Table 5 input axis, learning fixed to adaptation + prototypes
    + [("adapted_proto", i) for i in INPUTS]
)

PROCL_FILE = "data/{ds}.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis.jsonl"

# ----------------------------------------------------------- generative ----
# ft_llm_cl_original.py does not train on the stored prompt: formatting_prompts_func
# calls prune_prompt_messages on every sample, which REBUILDS the system prompt from
# the --include_* flags and silently drops any section not named. Passing only
# --suffix therefore collapses every variant to the bare target utterance (256 chars
# vs 3.7-4.7k), so the flags below are what actually selects the input composition.
# The authors' scripts/all_train.sh omits them too.
GEN_BASE = [
    "--include_conversation_context",
    "--include_speaker_description",
    "--include_explicit_emotion",
    "--include_implicit_emotion",
    "--include_reference_similar_emotions",
]

# Table 2 rows. "text" is the reproduced PRC-Emo prompt; the others add cues.
# (file suffix, extra include flags)
GEN_VARIANTS = {
    "text":    ("",         []),
    "aud":     ("_Aud",     ["--include_audio_description"]),
    "vis":     ("_Vis",     ["--include_visual_description"]),
    "aud_vis": ("_Aud_Vis", ["--include_audio_description", "--include_visual_description"]),
}


# ------------------------------------------------------------------ C2 ----
# C2 -- the generative vs discriminative comparison is confounded as it stands.
# The two routes differ in input as well as in
# objective: ProCL's prompt drops the speaker description, the explicit/implicit
# interpretations and the retrieved demonstrations. These runs swap the inputs so
# input and objective can be separated, giving a 2x2:
#
#                     | reduced input (ctx+aud+vis) | full PRC-Emo prompt
#   ------------------+-----------------------------+---------------------
#   ProCL (discrim.)  | c2_procl_reduced            | c2_procl_full
#   generative        | c2_gen_reduced              | gen__*__aud_vis (existing)
#
# The ProCL arms are re-run rather than reusing the main matrix because the LoRA
# collator truncates at --lora_max_length (default 512, dataset.py:125) and ProCL
# appends the extra PRC-Emo sections LAST. At 512 the full prompt loses them for
# 86.5% of IEMOCAP / 44.6% of MELD and silently degenerates into the reduced
# config. Both ProCL arms therefore use 4096 (longest full prompt: 3426 tokens),
# so the only thing that differs between them is the input.
C2_LORA_MAX_LENGTH = "4096"

# ProCL's own headline input, and the full PRC-Emo prompt.
C2_PROCL_REDUCED = ["--include_conversation_context", "--include_audio_description",
                    "--include_visual_description"]
C2_PROCL_FULL = C2_PROCL_REDUCED + ["--include_speaker_description",
                                    "--include_explicit_emotion",
                                    "--include_implicit_emotion",
                                    "--include_reference_similar_emotions"]
# The generative model restricted to ProCL's input: GEN_BASE minus the speaker
# description, interpretations and retrieval.
C2_GEN_REDUCED = ["--include_conversation_context", "--include_audio_description",
                  "--include_visual_description"]


def c2_procl_jobs(args):
    """ProCL under its own input vs the full PRC-Emo prompt."""
    jobs = []
    for ds in DATASETS:
        for arm, flags in [("reduced", C2_PROCL_REDUCED), ("full", C2_PROCL_FULL)]:
            for seed in SEEDS:
                tag = f"c2__procl__{ds}__{arm}__seed{seed}"
                cmd = [
                    args.python, "-u", "src/qwen3_embedding_mlp_emotion.py",
                    "--mode", "train_eval",
                    "--dataset", ds,
                    "--model_path", str(ROOT / "models/qwen_3_embedding_8b"),
                    "--seed", str(seed),
                    "--epochs", str(args.epochs),
                    "--supcon_lambda", str(args.supcon_lambda),
                    "--prototype_supcon_lambda", str(args.prototype_supcon_lambda),
                    "--prototype_temperature", "0.07",
                    "--prototype_warmup_epochs", "1",
                    "--lora_max_length", C2_LORA_MAX_LENGTH,
                    "--train_file", PROCL_FILE.format(ds=ds, split="train"),
                    "--valid_file", PROCL_FILE.format(ds=ds, split="valid"),
                    "--test_file", PROCL_FILE.format(ds=ds, split="test"),
                    "--output_dir", str(ROOT / "checkpoints" / tag),
                    "--results_json", str(ROOT / "results/procl" / f"{tag}.json"),
                    "--run_tag", tag,
                ] + LEARNING["adapted_proto"] + flags
                jobs.append({
                    "tag": tag, "family": "procl", "dataset": ds,
                    "learning": "adapted_proto", "input": f"c2_{arm}", "seed": seed,
                    "cmd": cmd,
                    "priority": job_priority("procl", ds, tag),
                    "log": str(ROOT / "logs/procl" / f"{tag}.log"),
                    "result": str(ROOT / "results/procl" / f"{tag}.json"),
                })
    return jobs


def c2_gen_jobs(args):
    """The generative model restricted to ProCL's input."""
    jobs = []
    for ds in DATASETS:
        for seed in SEEDS:
            tag = f"c2__gen__{ds}__reduced__seed{seed}"
            cmd = [
                args.python, "-u", "src/ft_llm_cl_original.py",
                "--do_train", "--do_eval_dev", "--do_eval_test",
                "--curriculum", "--bucket_number", "2", "--curriculum_update_epochs", "1",
                "--base_model_id", str(ROOT / "models/qwen_3_8b"),
                "--ft_model_id", tag,
                "--data_name", ds,
                "--prompting_type", "ImplicitEmotion_V3",
                "--extract_prompting_llm_id", "qwen_3_14b",
                "--window", "5", "--kshot", "0", "--epoch", "4",
                "--max_seq_len", "2048",
                "--eval_max_seq_len", "4096",
                "--max_steps", "-1",
                "--lr_scheduler", "linear", "--lr", "3e-4", "--lora_r", "32",
                "--eval_delay", "100000",
                "--seed", str(seed),
                "--data_folder", "./data/",
                "--output_folder", str(ROOT / "checkpoints_gen") + "/",
            ] + C2_GEN_REDUCED + ["--suffix", "_Aud_Vis"]
            jobs.append({
                "tag": tag, "family": "generative", "dataset": ds,
                "variant": "c2_reduced", "seed": seed,
                "cmd": cmd,
                "priority": job_priority("generative", ds, tag),
                "log": str(ROOT / "logs/gen" / f"{tag}.log"),
                "result": str(ROOT / "checkpoints_gen" / tag / "all_phase_test_results.json"),
            })
    return jobs


# ------------------------------------------------------------------ R3 ----
# Component contributions are not isolated by the two-axis table: Table 5 varies
# adaptation x prototypes jointly. This removes ONE
# component at a time from the full ProCL configuration, on a fixed input
# (context + audio + visual) and a fixed learning setup, so each row is a single
# controlled change. Scoped to IEMOCAP, matching Table 5.
#
# Fusion is final_probs = alpha * mlp_probs + (1 - alpha) * proto_probs
# (common/models.py:114), so a fixed alpha of 1.0 is classifier-only and 0.0 is
# prototype-only. --prototype_fixed_alpha also freezes the parameter
# (requires_grad=False), which is what makes these two rows clean ablations.
# Each arm states the values it overrides, so every flag is emitted exactly once
# and nothing depends on argparse's last-duplicate-wins behaviour.
# keys: supcon lambda, prototype supcon lambda, fixed alpha, keep memory bank
R3_ABLATIONS = {
    # supervised contrastive loss off; the memory bank then has nothing to feed
    "no_supcon":     dict(supcon=0.0, membank=True),
    # class-balanced memory bank off -> in-batch supervised contrastive only
    "no_membank":    dict(membank=False),
    # prototypes still score and fuse, but the prototype contrastive loss is off
    "no_proto_loss": dict(proto=0.0, membank=True),
    # probability fusion off, classifier only
    "mlp_only":      dict(alpha="1.0", membank=True),
    # probability fusion off, prototype scoring only
    "proto_only":    dict(alpha="0.0", membank=True),
}
R3_DATASETS = ["iemocap"]


def r3_jobs(args):
    """One-component-at-a-time ablation of the full ProCL configuration."""
    jobs = []
    base = LEARNING["adapted_proto"]
    for ds in R3_DATASETS:
        for arm, extra in R3_ABLATIONS.items():
            for seed in SEEDS:
                tag = f"r3__ablate__{ds}__{arm}__seed{seed}"
                learning = list(base)
                if not extra.get("membank", True):
                    learning = [f for f in learning if f != "--use_memory_bank_supcon"]
                supcon = extra.get("supcon", args.supcon_lambda)
                proto = extra.get("proto", args.prototype_supcon_lambda)
                extra_flags = []
                if "alpha" in extra:
                    extra_flags = ["--prototype_fixed_alpha", extra["alpha"]]
                cmd = [
                    args.python, "-u", "src/qwen3_embedding_mlp_emotion.py",
                    "--mode", "train_eval",
                    "--dataset", ds,
                    "--model_path", str(ROOT / "models/qwen_3_embedding_8b"),
                    "--seed", str(seed),
                    "--epochs", str(args.epochs),
                    "--supcon_lambda", str(supcon),
                    "--prototype_supcon_lambda", str(proto),
                    "--prototype_temperature", "0.07",
                    "--prototype_warmup_epochs", "1",
                    "--eval_valid_split",
                    "--train_file", PROCL_FILE.format(ds=ds, split="train"),
                    "--valid_file", PROCL_FILE.format(ds=ds, split="valid"),
                    "--test_file", PROCL_FILE.format(ds=ds, split="test"),
                    "--output_dir", str(ROOT / "checkpoints" / tag),
                    "--results_json", str(ROOT / "results/procl" / f"{tag}.json"),
                    "--run_tag", tag,
                ] + learning + INPUTS["ctx_aud_vis"] + extra_flags
                jobs.append({
                    "tag": tag, "family": "procl", "dataset": ds,
                    "learning": f"r3_{arm}", "input": "ctx_aud_vis", "seed": seed,
                    "cmd": cmd,
                    "priority": job_priority("procl", ds, tag),
                    "log": str(ROOT / "logs/procl" / f"{tag}.log"),
                    "result": str(ROOT / "results/procl" / f"{tag}.json"),
                })
    return jobs


# --------------------------------------------------------- prioritisation ----
# Runs are ordered by what the paper's claims depend on, not by convenience. The
# decisive open questions are the confounded comparison (C2) and the
# un-isolated components (R3), and every headline claim in the paper is an
# IEMOCAP number, so IEMOCAP finishes before MELD starts. Frozen rows are cheap
# (one embedding pass, no LoRA training) and complete Table 5's learning axis, so
# they ride along with the IEMOCAP block. MELD generative is the single most
# expensive block in the matrix and supports one table column, so it goes last.
def job_priority(family, dataset, tag, learning="", input_name=""):
    iemocap = dataset == "iemocap"
    if tag.startswith("c2__"):
        return 0                      # the confound item
    if family == "procl":
        if tag.startswith("r3__"):
            return 2                  # component isolation (IEMOCAP only)
        if tag.startswith("c3__"):
            return 3                  # encoding variant (IEMOCAP only)
        frozen = "frozen" in learning
        if iemocap:
            return 1 if not frozen else 1   # headline Table 3/5 rows + cheap frozen axis
        return 4 if not frozen else 5       # MELD last
    # generative queue has its own GPU, so it is ordered independently
    if tag.startswith("c3__"):
        return 2
    # gen__<ds>__aud_vis is the native-full-prompt cell of the C2 2x2: the
    # c2__gen__* jobs only cover the swapped (reduced) input. Without this cell
    # the MELD 2x2 cannot close, so it carries C2's priority on both datasets.
    if "__aud_vis__" in tag:
        return 0
    return 1 if iemocap else 4


# ------------------------------------------------------------------ C3 ----
# C3 -- the symbolic encoding may itself explain the negative visual result,
# because the face is reduced to one peak
# Action Unit frame that often captures articulation rather than emotion. These runs
# repeat the headline configuration of each route on prompts with the speech-related
# mouth units removed (AU10 "Upper lip raiser", AU25 "Lips part", AU26 "Jaw drop" --
# 34.5% of all detected units), built by scripts/derive_no_mouth_au.py.
#
# Scope note for the paper: this is mouth-unit EXCLUSION, not multi-frame
# aggregation. The openface artefacts store one
# pre-aggregated description per utterance with no per-frame data, so multi-frame
# aggregation would need OpenFace re-run on raw video, which is unavailable here.
# The matching baselines already exist: procl__iemocap__adapted_proto__ctx_aud_vis__*
# and gen__iemocap__aud_vis__*.
C3_FILE = "data/{ds}.{split}.0shot_w5_ImplicitEmotion_V3_qwen_3_14b_Aud_Vis_NoMouthAU.jsonl"


def c3_jobs(args):
    """Headline configuration of each route, with mouth Action Units removed."""
    jobs = []
    ds = "iemocap"
    for seed in SEEDS:
        tag = f"c3__procl__{ds}__nomouthau__seed{seed}"
        cmd = [
            args.python, "-u", "src/qwen3_embedding_mlp_emotion.py",
            "--mode", "train_eval", "--dataset", ds,
            "--model_path", str(ROOT / "models/qwen_3_embedding_8b"),
            "--seed", str(seed), "--epochs", str(args.epochs),
            "--supcon_lambda", str(args.supcon_lambda),
            "--prototype_supcon_lambda", str(args.prototype_supcon_lambda),
            "--prototype_temperature", "0.07", "--prototype_warmup_epochs", "1",
            "--eval_valid_split",
            "--train_file", C3_FILE.format(ds=ds, split="train"),
            "--valid_file", C3_FILE.format(ds=ds, split="valid"),
            "--test_file", C3_FILE.format(ds=ds, split="test"),
            "--output_dir", str(ROOT / "checkpoints" / tag),
            "--results_json", str(ROOT / "results/procl" / f"{tag}.json"),
            "--run_tag", tag,
        ] + LEARNING["adapted_proto"] + INPUTS["ctx_aud_vis"]
        jobs.append({"tag": tag, "family": "procl", "dataset": ds,
                     "learning": "adapted_proto", "input": "c3_nomouthau", "seed": seed,
                     "cmd": cmd, "priority": job_priority("procl", ds, tag),
                     "log": str(ROOT / "logs/procl" / f"{tag}.log"),
                     "result": str(ROOT / "results/procl" / f"{tag}.json")})

        gtag = f"c3__gen__{ds}__nomouthau__seed{seed}"
        gcmd = [
            args.python, "-u", "src/ft_llm_cl_original.py",
            "--do_train", "--do_eval_dev", "--do_eval_test",
            "--curriculum", "--bucket_number", "2", "--curriculum_update_epochs", "1",
            "--base_model_id", str(ROOT / "models/qwen_3_8b"),
            "--ft_model_id", gtag, "--data_name", ds,
            "--prompting_type", "ImplicitEmotion_V3",
            "--extract_prompting_llm_id", "qwen_3_14b",
            "--window", "5", "--kshot", "0", "--epoch", "4",
            "--max_seq_len", "2048", "--eval_max_seq_len", "4096", "--max_steps", "-1",
            "--lr_scheduler", "linear", "--lr", "3e-4", "--lora_r", "32",
            "--eval_delay", "100000", "--seed", str(seed),
            "--data_folder", "./data/",
            "--output_folder", str(ROOT / "checkpoints_gen") + "/",
        ] + GEN_BASE + ["--include_audio_description", "--include_visual_description",
                        "--suffix", "_Aud_Vis_NoMouthAU"]
        jobs.append({"tag": gtag, "family": "generative", "dataset": ds,
                     "variant": "c3_nomouthau", "seed": seed,
                     "cmd": gcmd, "priority": job_priority("generative", ds, gtag),
                     "log": str(ROOT / "logs/gen" / f"{gtag}.log"),
                     "result": str(ROOT / "checkpoints_gen" / gtag / "all_phase_test_results.json")})
    return jobs


def procl_jobs(args):
    jobs = []
    for ds in DATASETS:
        for learning, inp in PROCL_CELLS:
            for seed in SEEDS:
                tag = f"procl__{ds}__{learning}__{inp}__seed{seed}"
                adapted = "adapted" in learning
                cmd = [
                    args.python, "-u", "src/qwen3_embedding_mlp_emotion.py",
                    "--mode", "train_eval",
                    "--dataset", ds,
                    "--model_path", str(ROOT / "models/qwen_3_embedding_8b"),
                    "--seed", str(seed),
                    "--epochs", str(args.epochs),
                    "--supcon_lambda", str(args.supcon_lambda),
                    "--prototype_supcon_lambda", str(args.prototype_supcon_lambda),
                    "--prototype_temperature", "0.07",
                    "--prototype_warmup_epochs", "1",
                    "--train_file", PROCL_FILE.format(ds=ds, split="train"),
                    "--valid_file", PROCL_FILE.format(ds=ds, split="valid"),
                    "--test_file", PROCL_FILE.format(ds=ds, split="test"),
                    "--output_dir", str(ROOT / "checkpoints" / tag),
                    "--results_json", str(ROOT / "results/procl" / f"{tag}.json"),
                    "--run_tag", tag,
                ] + (["--load_in_4bit"] if args.procl_precision == "4bit" else []) \
                  + LEARNING[learning] + INPUTS[inp]
                jobs.append({
                    "tag": tag,
                    "family": "procl",
                    "dataset": ds,
                    "learning": learning,
                    "input": inp,
                    "seed": seed,
                    "cmd": cmd,
                    # LoRA runs fine-tune the 8B encoder; schedule them first so the
                    # long pole starts early.
                    "priority": job_priority("procl", ds, tag, learning, inp),
                    "log": str(ROOT / "logs/procl" / f"{tag}.log"),
                    "result": str(ROOT / "results/procl" / f"{tag}.json"),
                })
    return jobs


def gen_jobs(args):
    jobs = []
    for ds in DATASETS:
        for variant, (suffix, extra_flags) in GEN_VARIANTS.items():
            for seed in SEEDS:
                tag = f"gen__{ds}__{variant}__seed{seed}"
                # data/ is a directory of symlinks to ../Emo-Qwen/data plus the
                # IEMOCAP audio-only / visual-only prompts derived by
                # scripts/derive_modality_variants.py, so one folder serves every variant.
                folder = "./data/"
                cmd = [
                    args.python, "-u", "src/ft_llm_cl_original.py",
                    "--do_train", "--do_eval_dev", "--do_eval_test",
                    "--curriculum", "--bucket_number", "2", "--curriculum_update_epochs", "1",
                    "--base_model_id", str(ROOT / "models/qwen_3_8b"),
                    "--ft_model_id", tag,
                    "--data_name", ds,
                    "--prompting_type", "ImplicitEmotion_V3",
                    "--extract_prompting_llm_id", "qwen_3_14b",
                    "--window", "5", "--kshot", "0", "--epoch", "4",
                    "--max_seq_len", "2048",
                    # Eval truncates at this cap; training packs into --max_seq_len blocks.
                    # Longest test prompt across all 8 configs is 3808 tokens, and
                    # truncating one drops the "<|im_start|>assistant" marker, which
                    # silently voids that prediction. 2048 cost 91/1623 IEMOCAP
                    # predictions (5.6%); MELD maxes out at 1114 and is unaffected.
                    "--eval_max_seq_len", "4096",
                    "--max_steps", "-1",
                    "--lr_scheduler", "linear", "--lr", "3e-4", "--lora_r", "32",
                    "--eval_delay", "100000",
                    "--seed", str(seed),
                    "--data_folder", folder,
                    "--output_folder", str(ROOT / "checkpoints_gen") + "/",
                ] + GEN_BASE + extra_flags
                if suffix:
                    cmd += ["--suffix", suffix]
                jobs.append({
                    "tag": tag,
                    "family": "generative",
                    "dataset": ds,
                    "variant": variant,
                    "seed": seed,
                    "cmd": cmd,
                    "priority": job_priority("generative", ds, tag),
                    "log": str(ROOT / "logs/gen" / f"{tag}.log"),
                    "result": str(ROOT / "checkpoints_gen" / tag / "all_phase_test_results.json"),
                })
    return jobs


# ------------------------------------------------------------------ T3 ----
# T3: does MELD's neutral imbalance, rather than the cues, limit the generative
# route? Identical to gen__meld__text but with the focal-loss objective
# (gamma = 2) in place of label-token cross entropy, so the pair isolates the
# loss. Reported in paper Table 1 as the "matched Qwen3 diagnostic" row against
# the "matched Qwen3 baseline" (= gen__meld__text).
#
# These three runs were originally launched by hand, outside this script, which
# is why the matrix it built was 45 configs and not 46. Building them here keeps
# the manifest the single source of truth.
def t3_jobs(args):
    ds = "meld"
    suffix, extra_flags = GEN_VARIANTS["text"]
    jobs = []
    for seed in SEEDS:
        tag = f"t3__gen__{ds}__focal__seed{seed}"
        cmd = [
            args.python, "-u", "src/ft_llm_cl_original.py",
            "--do_train", "--do_eval_dev", "--do_eval_test",
            "--curriculum", "--bucket_number", "2", "--curriculum_update_epochs", "1",
            "--base_model_id", str(ROOT / "models/qwen_3_8b"),
            "--ft_model_id", tag,
            "--data_name", ds,
            "--prompting_type", "ImplicitEmotion_V3",
            "--extract_prompting_llm_id", "qwen_3_14b",
            "--window", "5", "--kshot", "0", "--epoch", "4",
            "--max_seq_len", "2048",
            "--eval_max_seq_len", "4096",
            "--max_steps", "-1",
            "--lr_scheduler", "linear", "--lr", "3e-4", "--lora_r", "32",
            "--eval_delay", "100000",
            "--seed", str(seed),
            "--data_folder", "./data/",
            "--output_folder", str(ROOT / "checkpoints_gen") + "/",
            "--use_focal_loss",
        ] + GEN_BASE + extra_flags
        if suffix:
            cmd += ["--suffix", suffix]
        jobs.append({
            "tag": tag,
            "family": "generative",
            "dataset": ds,
            "variant": "focal",
            "seed": seed,
            "cmd": cmd,
            "priority": 5,
            "log": str(ROOT / "logs/gen" / f"{tag}.log"),
            "result": str(ROOT / "checkpoints_gen" / tag / "all_phase_test_results.json"),
        })
    return jobs


def main():
    global SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=os.environ.get("PROCL_PYTHON", sys.executable),
                    help="interpreter written into every job command; defaults to $PROCL_PYTHON "
                         "or the one running this script")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--supcon_lambda", type=float, default=0.3)
    ap.add_argument("--prototype_supcon_lambda", type=float, default=0.1)
    ap.add_argument("--procl_precision", choices=["4bit", "fp16"], default="fp16",
                    help="fp16 runs the encoder unquantised. On this hardware 4-bit NF4 "
                         "dequantisation costs 15.2 s/step vs 3.48 s/step for fp16 "
                         "(20.7 GB of 80 GB), with no memory benefit worth having.")
    ap.add_argument("--seeds", default=",".join(str(x) for x in SEEDS),
                    help="Comma-separated seeds to build the matrix over "
                         "(default: %(default)s).")
    ap.add_argument("--families", default="procl,generative,c2,r3,c3,t3")
    ap.add_argument("--out", default="jobs.json")
    args = ap.parse_args()

    SEEDS = [int(x) for x in args.seeds.split(",") if x.strip()]
    if len(set(SEEDS)) != len(SEEDS):
        ap.error(f"--seeds has duplicates: {SEEDS}")
    print(f"building over {len(SEEDS)} seeds: {SEEDS}")

    families = {f.strip() for f in args.families.split(",") if f.strip()}
    jobs = []
    if "procl" in families:
        jobs += procl_jobs(args)
    if "generative" in families:
        jobs += gen_jobs(args)
    if "c2" in families:
        jobs += c2_procl_jobs(args) + c2_gen_jobs(args)
    if "r3" in families:
        jobs += r3_jobs(args)
    if "c3" in families:
        jobs += c3_jobs(args)
    if "t3" in families:
        jobs += t3_jobs(args)

    Path(args.out).write_text(json.dumps(jobs, indent=2))
    print(f"wrote {args.out}: {len(jobs)} jobs")
    for fam in sorted({j["family"] for j in jobs}):
        sub = [j for j in jobs if j["family"] == fam]
        print(f"  {fam}: {len(sub)} runs "
              f"({len(sub)//len(SEEDS)} configs x {len(SEEDS)} seeds)")


if __name__ == "__main__":
    main()
