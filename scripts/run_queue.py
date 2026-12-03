#!/usr/bin/env python3
"""Run the job matrix across the free A100s, one job per GPU.

Resumable: a job whose result file already exists is skipped, so the queue can be
stopped and restarted without losing completed runs.
"""
import argparse
import json
import re
import os
import queue
import sys
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_LOCK = threading.Lock()


def log(msg: str) -> None:
    with STATE_LOCK:
        print(f"[{datetime.now().strftime('%F %T')}] {msg}", flush=True)


def record(state_path: Path, tag: str, entry: dict) -> None:
    with STATE_LOCK:
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        state[tag] = entry
        state_path.write_text(json.dumps(state, indent=2))



# Regenerating the result documents after every finished run is what keeps the
# paper tables current without anyone remembering to do it. It is serialised on
# its own lock, never runs concurrently with itself, and a failure here must not
# affect the queue: a broken document is recoverable, a lost run is not.
MAX_ATTEMPTS = 2  # one retry; see the requeue note in worker()
DOC_LOCK = threading.Lock()
DOC_SCRIPTS = ["scripts/paired_tests.py", "scripts/aggregate_results.py"]
# Extra import path for the document builders (numpy, reportlab), if they are not
# installed in PROCL_DOC_PYTHON. Leave unset to inherit the ambient PYTHONPATH.
PYLIBS = os.environ.get("PROCL_PYLIBS", "")
# The document scripts need numpy and reportlab, which only exist in the procl
# env. sys.executable is whatever python launched the supervisor, and when that
# was the base env every refresh died on "No module named numpy" while the queue
# kept logging "refreshed", so the PDFs silently went stale. Pin the interpreter.
DOC_PY = os.environ.get("PROCL_DOC_PYTHON", sys.executable)


def refresh_documents(tag: str) -> None:
    if not DOC_LOCK.acquire(blocking=False):
        return  # another worker is already rebuilding; its run will include this result
    try:
        env = dict(os.environ)
        if PYLIBS:
            env["PYTHONPATH"] = PYLIBS
        env.pop("CUDA_VISIBLE_DEVICES", None)  # document build must never touch a GPU
        for script in DOC_SCRIPTS:
            path = ROOT / script
            if not path.exists():
                continue
            try:
                # paired_tests.py is I/O-bound on the generative result files and
                # took 8 min wall while four training jobs were running, so the
                # old 10-min cap was close enough to silently truncate a refresh
                # and leave the documents stale without any failure being obvious.
                r = subprocess.run([DOC_PY, str(path)], cwd=ROOT, env=env,
                                   capture_output=True, text=True, timeout=2400)
                if r.returncode != 0:
                    log(f"[docs] {script} failed rc={r.returncode}: {r.stderr.strip()[:200]}")
            except Exception as exc:
                log(f"[docs] {script} raised {type(exc).__name__}: {exc}")
        try:
            subprocess.run([DOC_PY, str(ROOT / "scripts/aggregate_results.py")],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        except Exception:
            pass
        log(f"[docs] refreshed after {tag}")
    finally:
        DOC_LOCK.release()


# A ProCL failure here is a memory ceiling: the contrastive arms at
# --lora_max_length 4096 die reproducibly on one long batch (observed twice at
# epoch 5, step 56/369 of c2__procl__iemocap__full__seed43). Halving the
# micro-batch and doubling accumulation keeps the EFFECTIVE batch identical, and
# the supervised-contrastive negatives are drawn from the class-balanced memory
# bank (memory_per_class=128) rather than from the batch, so the loss the arm
# optimises is unchanged -- only its peak activation memory drops.
PROCL_DEFAULT_MICRO_BATCH = 14
PROCL_DEFAULT_GRAD_ACCUM = 8


def _get_int_flag(cmd, flag, default):
    return int(cmd[cmd.index(flag) + 1]) if flag in cmd else default


def _set_int_flag(cmd, flag, value):
    if flag in cmd:
        cmd[cmd.index(flag) + 1] = str(value)
    else:
        cmd += [flag, str(value)]
    return cmd


def shrink_footprint(cmd):
    """Halve the micro-batch, double accumulation; effective batch unchanged."""
    cmd = list(cmd)
    if "src/qwen3_embedding_mlp_emotion.py" not in " ".join(cmd):
        return cmd  # generative jobs use TRL and are tuned separately
    bs = _get_int_flag(cmd, "--lora_batch_size", PROCL_DEFAULT_MICRO_BATCH)
    ga = _get_int_flag(cmd, "--lora_grad_accum_steps", PROCL_DEFAULT_GRAD_ACCUM)
    if bs <= 1:
        return cmd
    new_bs = max(1, bs // 2)
    cmd = _set_int_flag(cmd, "--lora_batch_size", new_bs)
    cmd = _set_int_flag(cmd, "--lora_grad_accum_steps", ga * (bs // new_bs))
    return cmd


# Tags already proven to hit the memory ceiling on attempt 1. Letting the
# generic retry discover this again costs ~170 min of a GPU before the first
# attempt dies at epoch 5, so these start shrunk. The shrink keeps the
# effective batch at 14*8 = 7*16 = 112 and the memory-bank SupCon negatives are
# unaffected, so the run is numerically the same experiment as its sibling
# seeds -- only its peak activation memory is lower.
PRESHRINK = {"c2__procl__iemocap__full__seed43"}


# A job that dies in the first few minutes did not hit a batch-size ceiling: it
# could not even place the frozen 8B weights, because a co-tenant had filled the
# card. Ten seed-44 arms were lost this way in three minutes on 2026-11-16,
# because the failure is instantaneous and so both attempts plus the shrink were
# spent against a condition that had nothing to do with the configuration.
# Shrinking the micro-batch cannot help here -- the weights are the same size at
# any batch -- so wait for the card instead, and do not charge it as an attempt.
TRANSIENT_SECS = 300
MAX_TRANSIENT = 6
TRANSIENT_WAIT = 300  # grows linearly: 5, 10, 15, ... min, ~105 min in total
TRANSIENT_MARKS = (
    # on driver 450.80.02 this assert IS the out-of-memory message; see the
    # PYTORCH_CUDA_ALLOC_CONF note in worker()
    "nvmlDeviceGetNvLinkRemoteDeviceType",
    "CUDA out of memory",
    "CUDA error: out of memory",
)


def is_transient(log_path: Path, dur: float) -> bool:
    """True when the failure looks like 'the GPU was full', not 'this config is too big'."""
    if dur > TRANSIENT_SECS:
        return False
    try:
        tail = log_path.read_text(errors="ignore")[-8000:]
    except OSError:
        return False
    return any(m in tail for m in TRANSIENT_MARKS)


# How much memory a family needs to place its weights. ProCL loads the 8B
# embedding model in fp16 (~16 GiB) and transformers' caching_allocator_warmup
# then asks for one contiguous chunk of half the model's bytes; the generative
# arms load the same model in 4-bit (~5.5 GiB) and so ask for far less.
#
# On 2026-11-16 GPU 0 reported 32 GiB free yet refused a single 12 GiB block:
# another tenant's three long-lived jobs (Rashmi's federated-learning runs, same
# UID, different project) had fragmented the card. Every one of GPU 0's 22
# failures was a ProCL fp16 arm and all four of its successes were 4-bit
# generative arms, so the card is not broken -- it is unusable for fp16 only.
# Probing with the real allocation before committing a job is the only reliable
# test: free memory as reported by NVML does not predict it.
# (contiguous GiB, total GiB). The contiguous figure is the single block
# transformers' caching_allocator_warmup demands before any weight is read:
#
#     torch.empty(byte_count // factor, dtype=torch.float16, device=device)
#
# byte_count is in BYTES but torch.empty's first argument is an ELEMENT count,
# so with factor=2 and float16 the call asks for byte_count/2 elements = exactly
# byte_count bytes -- the model's full size in one contiguous block (14.1 GiB
# for Qwen3-Embedding-8B in fp16), not the half the name suggests.
#
# That is why GPU 0 failed 22 ProCL arms while reporting 32 GiB free: three
# foreign processes had fragmented it down to a ~10 GiB largest block, and a
# 14.1 GiB contiguous request cannot be served out of 32 GiB of holes. The same
# card ran four 4-bit generative arms in that state without trouble, because
# their warmup block is only ~5.5 GiB. Free memory therefore does not predict
# this; the size of the largest single block does.
PROBE_GIB = {"procl": (15, 26), "generative": (6, 12)}
PROBE_COOLDOWN = 900  # a family that a GPU cannot host is re-probed after 15 min

_PROBE_SRC = (
    "import sys, torch\n"
    "contig, total = int(sys.argv[1]), int(sys.argv[2])\n"
    "GiB = 2**30 // 2  # float16 elements per GiB\n"
    "try:\n"
    "    held = [torch.empty(contig * GiB, dtype=torch.float16, device='cuda:0')]\n"
    "    for _ in range((total - contig) // 2):\n"
    "        held.append(torch.empty(2 * GiB, dtype=torch.float16, device='cuda:0'))\n"
    "    del held\n"
    "except Exception:\n"
    "    sys.exit(3)\n"
)


def gpu_can_host(gpu: str, job: dict) -> bool:
    """Try the largest single allocation the job will need, on that GPU."""
    contig, total = PROBE_GIB.get(job["family"], (15, 26))
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    try:
        r = subprocess.run([job["cmd"][0], "-I", "-c", _PROBE_SRC,
                            str(contig), str(total)],
                           cwd=ROOT, env=env, capture_output=True, timeout=300)
        return r.returncode == 0
    except Exception:
        return False  # a probe that cannot even run is not a GPU to trust


EXCLUSIVE = False


def gpu_is_idle(gpu: str) -> bool:
    """True when no training process of OURS is on that card.

    The cards here are 80 GiB and a generative job settles at ~20 GiB, so the
    memory probe alone would happily stack a second job onto a card that is
    already working. That is not free: the two jobs share SMs, and slowing a
    run that is already hours in, to start a new one sooner, loses more than it
    gains. A supervisor started alongside another one therefore waits for a
    card to actually empty. Other tenants' processes are not our business --
    the memory probe speaks for those.
    """
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        uuid = None
        for line in q.stdout.splitlines():
            idx, _, u = line.partition(",")
            if idx.strip() == str(gpu):
                uuid = u.strip()
        if uuid is None:
            return False
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        for line in a.stdout.splitlines():
            pid, _, u = line.partition(",")
            if u.strip() != uuid:
                continue
            try:
                cmd = Path(f"/proc/{pid.strip()}/cmdline").read_bytes().decode(
                    "utf-8", "replace")
            except Exception:
                continue
            if str(ROOT) in cmd and "run_queue.py" not in cmd:
                return False
        return True
    except Exception:
        return False  # cannot tell -> do not stack


RUNLOCK_DIR = ROOT / "run_locks"


def claim_tag(tag: str):
    """Claim a tag across supervisors, or return None if someone else holds it.

    jobs.json is read once at startup, so two supervisors can hold overlapping
    job lists and the result-file check cannot see a job that is RUNNING
    elsewhere -- its result does not exist yet. That is exactly how four jobs
    got started twice on 18 Nov. An O_EXCL lock file carrying the holder's pid
    closes it: the second supervisor to reach a tag loses the create and skips.
    A lock whose pid is gone is stale (killed supervisor) and is reclaimed.
    """
    RUNLOCK_DIR.mkdir(exist_ok=True)
    lock = RUNLOCK_DIR / f"{tag}.lock"
    for _ in range(2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                holder = int(lock.read_text().split()[0])
            except Exception:
                holder = -1
            alive = holder > 0 and Path(f"/proc/{holder}").exists()
            if alive:
                return None
            log(f"reclaiming stale lock for {tag} (pid {holder} gone)")
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
    return None


def release_tag(lock) -> None:
    try:
        if lock is not None:
            Path(lock).unlink()
    except FileNotFoundError:
        pass


class JobStore:
    """Priority-ordered jobs, handed out only to a GPU that can host them.

    A job no GPU can take stays in the store rather than being failed, so a
    card that frees up later still runs it.
    """

    def __init__(self, jobs):
        self.jobs = list(jobs)
        self.lock = threading.Lock()
        self.blocked = {}  # (gpu, family) -> time it may be probed again

    def take(self, gpu: str):
        """-> (job, None) to run it, (None, 'wait') to retry later, (None, None) when drained."""
        while True:
            with self.lock:
                if not self.jobs:
                    return None, None
                now = time.time()
                idx = next((i for i, j in enumerate(self.jobs)
                            if now >= self.blocked.get((gpu, j["family"]), 0.0)), None)
                if idx is None:
                    return None, "wait"
                job = self.jobs.pop(idx)
            # A run can finish outside this supervisor's lifetime -- an orphaned
            # child left alive across a re-prioritization, or a parallel queue --
            # and the startup filter cannot see those, because it ran before they
            # landed. Re-check here: taking such a job would re-run a finished
            # configuration and overwrite a real result file with it.
            if Path(job["result"]).exists():
                log(f"GPU{gpu} SKIP {job['tag']} "
                    f"(result already on disk, finished outside this supervisor)")
                continue
            if EXCLUSIVE and not gpu_is_idle(gpu):
                with self.lock:
                    self.jobs.append(job)
                    self.jobs.sort(key=lambda j: (j["priority"], j["seed"], j["tag"]))
                return None, "wait"
            lock = claim_tag(job["tag"])
            if lock is None:
                log(f"GPU{gpu} SKIP {job['tag']} "
                    f"(another supervisor is already running it)")
                continue
            if gpu_can_host(gpu, job):
                return (job, lock), None
            release_tag(lock)
            with self.lock:
                self.jobs.append(job)
                self.jobs.sort(key=lambda j: (j["priority"], j["seed"], j["tag"]))
                self.blocked[(gpu, job["family"])] = time.time() + PROBE_COOLDOWN
            c, t = PROBE_GIB.get(job["family"], (15, 26))
            log(f"GPU{gpu} SKIP {job['tag']} (cannot place {c} GiB contiguous "
                f"/ {t} GiB total; {job['family']} jobs deferred on this GPU "
                f"for {PROBE_COOLDOWN // 60} min)")

    def put_back(self, job: dict) -> None:
        with self.lock:
            self.jobs.append(job)
            self.jobs.sort(key=lambda j: (j["priority"], j["seed"], j["tag"]))


def worker(gpu: str, store: "JobStore", state_path: Path, dry_run: bool) -> None:
    while True:
        job, signal = store.take(gpu)
        if job is None:
            if signal == "wait":
                time.sleep(120)
                continue
            return
        job, runlock = job
        tag = job["tag"]
        log_path = Path(job["log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        Path(job["result"]).parent.mkdir(parents=True, exist_ok=True)

        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONPATH"] = str(ROOT / "src")
        env["HF_HUB_OFFLINE"] = "1"
        # This box runs driver 450.80.02, which does not export
        # nvmlDeviceGetNvLinkRemoteDeviceType. Any allocator path that reaches
        # for the NVML DriverAPI therefore dies with an INTERNAL ASSERT instead
        # of a clean OOM. Keeping expandable_segments off avoids that path, and
        # proactive reclaim at 80% makes the hard-OOM retry far less likely on a
        # GPU we share with another tenant.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                       "expandable_segments:False,garbage_collection_threshold:0.8")

        if dry_run:
            log(f"GPU{gpu} START {tag}")
            log(f"GPU{gpu} (dry-run) {' '.join(job['cmd'])}")
            release_tag(runlock)
            continue

        cmd = list(job["cmd"])
        if tag in PRESHRINK:
            cmd = shrink_footprint(cmd)
            log(f"GPU{gpu} PRESHRINK {tag} (known memory ceiling, halved micro-batch)")
        attempt = 0
        transient = 0
        while True:
            attempt += 1
            log(f"GPU{gpu} START {tag}")
            start = time.time()
            with open(log_path, "w") as lf:
                lf.write(f"# {' '.join(cmd)}\n# GPU {gpu}\n\n")
                lf.flush()
                proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf,
                                      stderr=subprocess.STDOUT)
            dur = time.time() - start
            ok = proc.returncode == 0 and Path(job["result"]).exists()
            log(f"GPU{gpu} {'DONE' if ok else 'FAIL'} {tag} rc={proc.returncode} "
                f"({dur/60:.1f} min)")
            if ok:
                break
            if is_transient(log_path, dur) and transient < MAX_TRANSIENT:
                transient += 1
                attempt -= 1  # the card was full; the configuration was never tested
                wait = TRANSIENT_WAIT * transient
                shutil.copy(log_path,
                            log_path.with_suffix(f".transient{transient}.log"))
                log(f"GPU{gpu} WAIT {tag} (GPU full at model load, "
                    f"transient {transient}/{MAX_TRANSIENT}, sleeping {wait/60:.0f} min)")
                time.sleep(wait)
                continue
            if attempt >= MAX_ATTEMPTS:
                break
            # Keep the failed log so the two attempts can be compared, then
            # retry here on the same GPU rather than requeueing: the failure
            # is a memory ceiling, not a scheduling accident, so the next
            # attempt has to ask for less memory, not merely run later.
            shutil.copy(log_path, log_path.with_suffix(f".attempt{attempt}.log"))
            cmd = shrink_footprint(cmd)
            log(f"GPU{gpu} RETRY {tag} "
                f"(attempt {attempt + 1}/{MAX_ATTEMPTS}, halved micro-batch)")

        record(state_path, tag, {
            "status": "done" if ok else "failed",
            "returncode": proc.returncode,
            "gpu": gpu,
            "seconds": round(dur, 1),
            "attempts": attempt,
            "transient_waits": transient,
            # record the command only when it differs from the queued one, so
            # the state file always shows what actually ran
            "cmd": cmd if cmd != job["cmd"] else None,
            "finished": datetime.now().isoformat(timespec="seconds"),
            "log": str(log_path),
            "result": job["result"],
        })
        release_tag(runlock)
        if ok:
            refresh_documents(tag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="jobs.json")
    ap.add_argument("--gpus", default="0,1,2,4")
    ap.add_argument("--state", default="run_state.json")
    ap.add_argument("--family", default="", help="Only run this family (procl|generative).")
    ap.add_argument("--only", default="", help=(
        "Regex on the tag. A second supervisor MUST be given a tag set disjoint "
        "from the running one's: jobs.json is read once at startup, so a "
        "supervisor cannot see jobs appended later, and --family alone will "
        "happily re-take a job another supervisor is already running."))
    ap.add_argument("--rerun-failed", action="store_true")
    ap.add_argument("--exclusive", action="store_true", help=(
        "Only place a job on a GPU that currently runs no training process of "
        "ours. For a supervisor running alongside another one."))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    global EXCLUSIVE
    EXCLUSIVE = args.exclusive

    jobs = json.loads(Path(args.jobs).read_text())
    if args.family:
        jobs = [j for j in jobs if j["family"] == args.family]
    if args.only:
        pat = re.compile(args.only)
        jobs = [j for j in jobs if pat.search(j["tag"])]

    state_path = ROOT / args.state
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    pending = []
    skipped = 0
    for job in jobs:
        done_before = Path(job["result"]).exists()
        prev = state.get(job["tag"], {})
        if done_before and prev.get("status") != "failed":
            skipped += 1
            continue
        if prev.get("status") == "failed" and not args.rerun_failed:
            skipped += 1
            continue
        pending.append(job)

    pending.sort(key=lambda j: (j["priority"], j["seed"], j["tag"]))
    log(f"{len(pending)} jobs to run, {skipped} skipped (already complete or failed)")

    store = JobStore(pending)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    threads = [threading.Thread(target=worker, args=(g, store, state_path, args.dry_run),
                                daemon=True) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log("queue drained")


if __name__ == "__main__":
    main()
