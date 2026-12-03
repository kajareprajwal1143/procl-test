#!/usr/bin/env python3
"""Download the two backbones, retrying on stalls. Resumes from partial files.

hf_transfer stalled partway through the first attempt, so it is left disabled
here and the download is retried with a bounded number of attempts instead.
"""
import sys
import time

from huggingface_hub import snapshot_download

REPOS = [
    ("Qwen/Qwen3-Embedding-8B", "models/qwen_3_embedding_8b"),
    ("Qwen/Qwen3-8B", "models/qwen_3_8b"),
]

for repo, dest in REPOS:
    for attempt in range(1, 21):
        try:
            print(f"=== {repo} attempt {attempt}", flush=True)
            path = snapshot_download(
                repo_id=repo,
                local_dir=dest,
                max_workers=4,
                etag_timeout=30,
                ignore_patterns=["*.pth", "*.gguf", "original/*"],
            )
            print(f"done -> {path}", flush=True)
            break
        except Exception as exc:
            print(f"!! attempt {attempt} failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(10)
    else:
        print(f"GIVING UP on {repo}", flush=True)
        sys.exit(1)

print("ALL MODELS READY", flush=True)
