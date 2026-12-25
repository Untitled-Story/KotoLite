#!/usr/bin/env python3
"""Run KotoLite training/eval jobs serially or in parallel with CPU pinning."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import TextIO

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kotolite.runner_config import JobSpec, RunMode, load_runner_config


def _make_preexec(cpu_ids: list[int] | None):
    if not cpu_ids or not hasattr(os, "sched_setaffinity"):
        return None

    target = set(cpu_ids)

    def _pin() -> None:
        os.sched_setaffinity(0, target)

    return _pin


def _build_env(job: JobSpec, gpu_id: str | None, omp_threads: int | None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(job.env)
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
    if omp_threads is not None:
        val = str(omp_threads)
        env["OMP_NUM_THREADS"] = val
        env["MKL_NUM_THREADS"] = val
        env["OPENBLAS_NUM_THREADS"] = val
    return env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run KotoLite jobs serially or in parallel with CPU affinity.")
    p.add_argument("--config", type=Path, required=True, help="Path to JSON runner config file")
    p.add_argument("--mode", choices=("serial", "parallel"), default=None, help="Override mode")
    p.add_argument("--concurrency", type=int, default=None, help="Override parallel worker count")
    p.add_argument(
        "--cpu-sets",
        type=str,
        default=None,
        help="Override per-slot CPU lists separated by ';' (e.g. '0-15;16-31')",
    )
    p.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Override per-slot GPU IDs separated by ',' (e.g. '0' or '0,1')",
    )
    p.add_argument("--omp-threads", type=int, default=None, help="Override OMP/MKL/OPENBLAS thread count")
    p.add_argument("--dry-run", action="store_true", help="Print slot/CPU/GPU assignments without executing")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cpu_sets_override = [s.strip() for s in args.cpu_sets.split(";") if s.strip()] if args.cpu_sets is not None else None
    gpu_ids_override = [g.strip() for g in args.gpu_ids.split(",") if g.strip()] if args.gpu_ids is not None else None
    mode_override: RunMode | None = args.mode  # type: ignore[assignment]

    cfg = load_runner_config(
        args.config,
        mode=mode_override,
        concurrency=args.concurrency,
        cpu_sets=cpu_sets_override,
        gpu_ids=gpu_ids_override,
        omp_threads=args.omp_threads,
    )
    parsed_cpus = cfg.validate(max_cpus=os.cpu_count())
    eff = cfg.effective_concurrency
    supports_affinity = hasattr(os, "sched_setaffinity")

    if parsed_cpus and not supports_affinity:
        print("[warn] os.sched_setaffinity unavailable on this platform; CPU pinning will be skipped.", flush=True)

    print(
        f"[runner] mode={cfg.mode} concurrency={eff} jobs={len(cfg.jobs)} omp_threads={cfg.omp_threads}",
        flush=True,
    )

    if args.dry_run:
        for i, job in enumerate(cfg.jobs):
            slot = i % eff
            cpu_desc = cfg.cpu_sets[slot] if cfg.cpu_sets is not None else "unpinned"
            gpu_desc = cfg.gpu_ids[slot % len(cfg.gpu_ids)] if cfg.gpu_ids is not None else "default"
            print(
                f"  [dry-run] job={job.name} slot={slot} cpus={cpu_desc} gpu={gpu_desc} "
                f"cmd={' '.join(job.command)}",
                flush=True,
            )
        return 0

    pending: deque[JobSpec] = deque(cfg.jobs)
    free_slots: deque[int] = deque(range(eff))
    running: dict[int, tuple[JobSpec, subprocess.Popen[bytes], TextIO | None, float]] = {}
    failures: list[tuple[str, int]] = []

    try:
        while pending or running:
            while pending and free_slots:
                slot = free_slots.popleft()
                job = pending.popleft()
                cpu_ids = parsed_cpus[slot] if parsed_cpus is not None else None
                gpu_id = cfg.gpu_ids[slot % len(cfg.gpu_ids)] if cfg.gpu_ids is not None else None
                env = _build_env(job, gpu_id, cfg.omp_threads)
                log_handle: TextIO | None = None
                stdout_target = None
                stderr_target = None
                if job.log_path:
                    log_file = Path(job.log_path)
                    log_file.parent.mkdir(parents=True, exist_ok=True)
                    log_handle = log_file.open("w", encoding="utf-8")
                    stdout_target = log_handle
                    stderr_target = subprocess.STDOUT

                cpu_desc = cfg.cpu_sets[slot] if cfg.cpu_sets is not None else "unpinned"
                gpu_desc = gpu_id if gpu_id is not None else "default"
                print(
                    f"[start] job={job.name} slot={slot} cpus={cpu_desc} gpu={gpu_desc}",
                    flush=True,
                )
                proc = subprocess.Popen(
                    job.command,
                    cwd=job.cwd,
                    env=env,
                    stdout=stdout_target,
                    stderr=stderr_target,
                    preexec_fn=_make_preexec(cpu_ids),
                )
                running[slot] = (job, proc, log_handle, time.monotonic())

            if not running:
                break

            finished_slots: list[int] = []
            for slot, (job, proc, log_handle, t0) in running.items():
                rc = proc.poll()
                if rc is not None:
                    dt = time.monotonic() - t0
                    if log_handle is not None:
                        log_handle.close()
                    status = "ok" if rc == 0 else f"failed(rc={rc})"
                    print(f"[done] job={job.name} slot={slot} status={status} elapsed={dt:.2f}s", flush=True)
                    if rc != 0:
                        failures.append((job.name, rc))
                    finished_slots.append(slot)

            for slot in finished_slots:
                del running[slot]
                free_slots.append(slot)

            if running:
                time.sleep(0.2)
    except KeyboardInterrupt:
        print("[runner] interrupted; terminating running jobs...", flush=True)
        for job, proc, log_handle, _ in running.values():
            proc.terminate()
            if log_handle is not None:
                log_handle.close()
        return 130

    if failures:
        print(f"[runner] finished with failures: {failures}", flush=True)
        return 1
    print(f"[runner] all {len(cfg.jobs)} jobs completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
