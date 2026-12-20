#!/usr/bin/env python3
"""Cooperative GPU lock for Stage 9 agents.

Serializes GPU test runs across agents so they never launch models at the same
time and OOM the 16 GB RTX 5070 Ti.  The lock is an OS-level ``flock`` on
``stage9/.gpu.lock``: it is released automatically if a process crashes or is
killed, so there are no stale-lock problems.

Usage:
    python stage9/tools/gpu_lock.py status
    python stage9/tools/gpu_lock.py run --min-free-gib 6 -- <command...>

Options for ``run``:
    --timeout SEC       max seconds to wait for the lock (default 900)
    --free-timeout SEC  max seconds to wait for enough free VRAM (default 300)
    --min-free-gib X    require at least X GiB free VRAM before starting
                        (default 0 = only serialize; still advised to set a
                        realistic value for your model/test)

The lock ONLY serializes cooperative Stage 9 agents.  Other workloads on the
machine (e.g. the user's training run) do not take this lock, so always check
``--min-free-gib`` / ``status`` before running a GPU test.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

STAGE9_DIR = Path(__file__).resolve().parents[1]
LOCK_PATH = Path(os.environ.get("STAGE9_GPU_LOCK", STAGE9_DIR / ".gpu.lock"))
META_PATH = LOCK_PATH.with_suffix(".lock.meta.json")


def _gpu_free_mib() -> int | None:
    """Return free GPU memory in MiB from nvidia-smi, or None if unavailable."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        # Single-GPU environment: take first line.
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _read_meta() -> dict | None:
    try:
        return json.loads(META_PATH.read_text())
    except Exception:
        return None


def _write_meta(cmd: list[str]) -> None:
    meta = {
        "pid": os.getpid(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cmd": " ".join(shlex.quote(c) for c in cmd),
        "free_mib_at_start": _gpu_free_mib(),
    }
    try:
        META_PATH.write_text(json.dumps(meta, indent=2))
    except Exception:
        pass


def _clear_meta() -> None:
    try:
        meta = _read_meta()
        if meta is None or meta.get("pid") == os.getpid():
            META_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def _acquire(timeout: float) -> bool:
    """Acquire the exclusive flock, polling until timeout (<=0 means try once)."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o666)
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd  # type: ignore[return-value]
        except BlockingIOError:
            if timeout <= 0 or time.monotonic() >= deadline:
                os.close(fd)
                return -1
            time.sleep(0.25)


def cmd_status() -> int:
    fd = _acquire(0)
    free = _gpu_free_mib()
    if fd >= 0:
        meta = _read_meta()
        os.close(fd)
        print(f"[gpu-lock] UNLOCKED. GPU free: {free} MiB")
        if meta:
            print(f"[gpu-lock] last holder: {meta.get('cmd')} (pid {meta.get('pid')}, {meta.get('time')})")
    else:
        meta = _read_meta()
        print(f"[gpu-lock] HELD. GPU free: {free} MiB")
        if meta:
            print(f"[gpu-lock] holder: pid {meta.get('pid')}, since {meta.get('time')}")
            print(f"[gpu-lock] cmd: {meta.get('cmd')}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if not args.command:
        print("[gpu-lock] error: pass a command after --", file=sys.stderr)
        return 2

    fd = _acquire(args.timeout)
    if fd < 0:
        free = _gpu_free_mib()
        meta = _read_meta()
        print(
            f"[gpu-lock] could not acquire lock within {args.timeout:.0f}s "
            f"(GPU free: {free} MiB; holder: {meta})",
            file=sys.stderr,
        )
        return 75  # EX_TEMPFAIL

    ok = False
    try:
        if args.min_free_gib > 0:
            deadline = time.monotonic() + max(0.0, args.free_timeout)
            while True:
                free = _gpu_free_mib()
                if free is not None and free >= args.min_free_gib * 1024:
                    break
                if free is None:
                    print("[gpu-lock] warning: nvidia-smi unavailable; skipping VRAM check", file=sys.stderr)
                    break
                if time.monotonic() >= deadline:
                    print(
                        f"[gpu-lock] not enough free VRAM: need {args.min_free_gib:.1f} GiB, "
                        f"have {free/1024:.1f} GiB after waiting {args.free_timeout:.0f}s. "
                        "Another workload (possibly the user's training) is holding the GPU.",
                        file=sys.stderr,
                    )
                    return 75
                time.sleep(1.0)

        _write_meta(args.command)
        env = os.environ.copy()
        env["STAGE9_GPU_LOCK_HELD"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        print(f"[gpu-lock] acquired (pid {os.getpid()}); running: "
              f"{' '.join(shlex.quote(c) for c in args.command)}", flush=True)
        proc = subprocess.run(args.command, env=env)
        ok = True
        return proc.returncode
    except KeyboardInterrupt:
        return 130
    finally:
        _clear_meta()
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        if ok:
            print("[gpu-lock] released", flush=True)


def main(argv: list[str] | None = None) -> int:
    # Accept "-- command..." without making argparse choke on command flags.
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run" and "--" in argv:
        i = argv.index("--")
        run_argv, command = argv[:i], argv[i + 1:]
    else:
        run_argv, command = argv, []

    p = argparse.ArgumentParser(description="Stage 9 cooperative GPU lock")
    sub = p.add_subparsers(dest="action")
    sub.add_parser("status", help="show lock state and free GPU memory")
    rp = sub.add_parser("run", help="run a command while holding the GPU lock")
    rp.add_argument("--timeout", type=float, default=900.0)
    rp.add_argument("--free-timeout", type=float, default=300.0)
    rp.add_argument("--min-free-gib", type=float, default=0.0)
    ns = p.parse_args(run_argv)
    if ns.action == "status":
        return cmd_status()
    if ns.action == "run":
        ns.command = command
        return cmd_run(ns)
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
