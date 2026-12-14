#!/usr/bin/env python3
"""Supervise bounded continuous V2 PPO rounds. Use --detach for background operation."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
from datetime import datetime, timezone

from checkpoint_v2 import atomic_file, score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CKPT = HERE / "checkpoints/rl_v2"
BEST = CKPT / "best_policy.pt"
LATEST = CKPT / "latest_policy.pt"
LOG = CKPT / "train_log.jsonl"


def now():
    return datetime.now(timezone.utc).isoformat()


def free_gb():
    return shutil.disk_usage(".").free / 1024**3


@contextlib.contextmanager
def pid_lock(path):
    # Never truncate until both the advisory lock and any legacy PID are checked.
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        if not path.exists() or not os.path.samestat(path.stat(), os.fstat(f.fileno())):
            yield None
            return
        f.seek(0)
        old = f.read().strip()
        if old.isdecimal() and int(old) > 0:
            try:
                os.kill(int(old), 0)
            except ProcessLookupError:
                pass
            except PermissionError:
                yield None
                return
            else:
                yield None
                return
        f.truncate(0)
        f.write(str(os.getpid()) + "\n")
        f.flush()
        try:
            yield f
        finally:
            if path.exists() and os.path.samestat(path.stat(), os.fstat(f.fileno())):
                path.unlink()


def metadata(path):
    if not path.exists():
        return {}
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    # Older BC checkpoints stored examine-only scores. Compare like with like.
    if path == BEST:
        ck["best_dev_pass"] = score(ck["eval_ex"], ck["eval_un"])
    return {"iter": int(ck["iter"]), "best_dev_pass": float(ck["best_dev_pass"])}


def last_logged_iter():
    if not LOG.exists():
        return 0
    latest = 0
    with LOG.open() as records:
        for line in records:
            try:
                latest = int(json.loads(line)["iter"])
            except (ValueError, KeyError, TypeError):
                continue  # interrupted append
    return latest


def run_round(args, lock, stop):
    previous = metadata(BEST)
    latest = metadata(LATEST)
    if previous and (not latest or latest["iter"] < previous["iter"]):
        raise RuntimeError("Best is ahead of latest. Restore the matching resume checkpoint.")
    if latest and not previous and latest["best_dev_pass"] >= 0:
        raise RuntimeError("Missing best checkpoint for existing policy")
    target = latest.get("iter", 0) + args.iters_per_round
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("train_rl_v2.py")),
           "--stage", "ppo", "--ppo-iters", str(args.iters_per_round), "--resume"]
    # Inherit the lock so a supervisor crash cannot allow a second writer.
    with subprocess.Popen(cmd, start_new_session=True, pass_fds=(lock.fileno(),)) as child:
        while child.poll() is None:
            if stop.wait(0.5):
                child.terminate()
                try:
                    return child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    return child.wait()
        if child.returncode == 0 and not stop.is_set():
            if metadata(LATEST).get("iter") != target or last_logged_iter() != target:
                raise RuntimeError(f"Round did not commit iteration {target}")
        return child.returncode


def supervise(args, lock):
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    state = dict(pid=os.getpid(), round=0, started_at=now(), best_dev_pass=None,
                 latest_iter=0, last_round_rc=None, best_ckpt=str(BEST), latest_ckpt=str(LATEST))

    def publish(status):
        state.update(status=status, updated_at=now(), free_gb=round(free_gb(), 3))
        with atomic_file(args.status) as file:
            file.write((json.dumps(state, indent=2, allow_nan=False)+"\n").encode())

    def refresh():
        state["latest_iter"] = last_logged_iter()
        state["best_dev_pass"] = metadata(BEST).get("best_dev_pass")
        state["latest_iter"] = metadata(LATEST).get("iter", state["latest_iter"])

    try:
        publish("starting")
        refresh()
        while not stop.is_set() and (not args.max_rounds or state["round"] < args.max_rounds):
            if free_gb() < 15:
                publish("paused_low_disk")
                stop.wait(60)
                continue
            state["round"] += 1
            publish("running")
            rc = run_round(args, lock, stop)
            state["last_round_rc"] = rc
            refresh()
            if stop.is_set():
                break
            if rc:
                raise RuntimeError(f"PPO child exited with code {rc}")
            publish("round_complete")
        publish("stopped" if stop.is_set() else "completed")
        return 0
    except Exception as exc:
        state["error"] = str(exc)
        publish("stopped" if stop.is_set() else "error")
        print(exc, file=sys.stderr)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters-per-round", type=int, default=6)
    parser.add_argument("--max-rounds", type=int, default=0, help="0 keeps training until stopped")
    parser.add_argument("--status", type=Path, default=HERE / "supervisor_status.json")
    parser.add_argument("--lock", type=Path, default=HERE / "supervisor.pid")
    parser.add_argument("--detach", action="store_true", help="log to v2/supervisor.log and return")
    args = parser.parse_args()
    if args.iters_per_round < 1 or args.max_rounds < 0:
        parser.error("Invalid round counts")
    args.status, args.lock = args.status.resolve(), args.lock.resolve()
    for path in (args.status, args.lock, CKPT, LOG, BEST, LATEST, CKPT / "surface_selector.pt",
                 HERE / "supervisor.log"):
        if HERE not in path.resolve().parents:
            parser.error(f"Path outside v2: {path}")
    if (args.status == args.lock or args.status.suffix != ".json" or args.lock.suffix != ".pid"
            or any(CKPT in p.parents for p in (args.status, args.lock))):
        parser.error("Use separate .json and .pid files outside the checkpoint directory")
    for path in (args.status, args.lock):
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.detach:
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()),
               *(arg for arg in sys.argv[1:] if arg != "--detach")]
        with (HERE / "supervisor.log").open("ab") as log:
            process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        print(f"Started PID {process.pid}, check {args.status} for readiness")
        return 0
    os.chdir(ROOT)
    with pid_lock(args.lock) as lock:
        if lock is None:
            print("Supervisor already active")
            return 0
        return supervise(args, lock)


if __name__ == "__main__":
    sys.exit(main())
