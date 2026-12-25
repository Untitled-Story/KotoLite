"""Serial/parallel job scheduling configuration with optional CPU affinity."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal

RunMode = Literal["serial", "parallel"]


def parse_cpu_list(spec: str, *, max_cpus: int | None = None) -> list[int]:
    """Parse a Linux cpulist string such as ``'0-3,8,10-11'`` into sorted unique CPU IDs."""
    text = spec.strip()
    if not text:
        raise ValueError("CPU list cannot be empty.")
    cpus: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty token in CPU list: {spec!r}")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Invalid CPU range {token!r} in {spec!r}")
            start, end = int(bounds[0]), int(bounds[1])
            if start > end:
                raise ValueError(f"CPU range start > end ({start} > {end}) in {spec!r}")
            cpus.update(range(start, end + 1))
        else:
            if not token.isdigit():
                raise ValueError(f"Invalid CPU id {token!r} in {spec!r}")
            cpus.add(int(token))
    result = sorted(cpus)
    if max_cpus is not None and result[-1] >= max_cpus:
        raise ValueError(f"CPU id {result[-1]} out of range (host has {max_cpus} CPUs).")
    return result


@dataclass(frozen=True)
class JobSpec:
    name: str
    command: list[str]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    log_path: str | None = None

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("Job name cannot be empty.")
        if not self.command or not all(isinstance(c, str) and c for c in self.command):
            raise ValueError(f"Job {self.name!r} must have a non-empty command list of strings.")


@dataclass(frozen=True)
class RunnerConfig:
    jobs: list[JobSpec]
    mode: RunMode = "serial"
    concurrency: int = 1
    cpu_sets: list[str] | None = None
    gpu_ids: list[str] | None = None
    omp_threads: int | None = None

    @property
    def effective_concurrency(self) -> int:
        return 1 if self.mode == "serial" else self.concurrency

    def validate(self, *, max_cpus: int | None = None) -> list[list[int]] | None:
        if self.mode not in ("serial", "parallel"):
            raise ValueError(f"mode must be 'serial' or 'parallel', got {self.mode!r}")
        if self.concurrency < 1:
            raise ValueError(f"concurrency must be >= 1, got {self.concurrency}")
        if self.omp_threads is not None and self.omp_threads < 1:
            raise ValueError(f"omp_threads must be >= 1, got {self.omp_threads}")
        if not self.jobs:
            raise ValueError("jobs list cannot be empty.")
        seen: set[str] = set()
        for job in self.jobs:
            job.validate()
            if job.name in seen:
                raise ValueError(f"Duplicate job name: {job.name!r}")
            seen.add(job.name)

        eff = self.effective_concurrency
        parsed_cpu_sets: list[list[int]] | None = None
        if self.cpu_sets is not None:
            if len(self.cpu_sets) < eff:
                raise ValueError(
                    f"cpu_sets has {len(self.cpu_sets)} entries, but effective concurrency is {eff}."
                )
            parsed_cpu_sets = [parse_cpu_list(s, max_cpus=max_cpus) for s in self.cpu_sets[:eff]]
        if self.gpu_ids is not None:
            if not self.gpu_ids or any(not str(g).strip() for g in self.gpu_ids):
                raise ValueError("gpu_ids must be a non-empty list of GPU ID strings.")
        return parsed_cpu_sets


def load_runner_config(
    path: Path,
    *,
    mode: RunMode | None = None,
    concurrency: int | None = None,
    cpu_sets: list[str] | None = None,
    gpu_ids: list[str] | None = None,
    omp_threads: int | None = None,
) -> RunnerConfig:
    """Load a JSON runner config with optional CLI overrides."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a JSON object: {path}")
    jobs = [
        JobSpec(
            name=str(item["name"]),
            command=[str(c) for c in item["command"]],
            cwd=item.get("cwd"),
            env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
            log_path=item.get("log_path"),
        )
        for item in raw.get("jobs", [])
    ]
    raw_cpu_sets = raw.get("cpu_sets")
    raw_gpu_ids = raw.get("gpu_ids")
    return RunnerConfig(
        jobs=jobs,
        mode=mode if mode is not None else raw.get("mode", "serial"),
        concurrency=concurrency if concurrency is not None else int(raw.get("concurrency", 1)),
        cpu_sets=cpu_sets if cpu_sets is not None else (list(raw_cpu_sets) if raw_cpu_sets is not None else None),
        gpu_ids=gpu_ids if gpu_ids is not None else ([str(g) for g in raw_gpu_ids] if raw_gpu_ids is not None else None),
        omp_threads=omp_threads if omp_threads is not None else (int(raw["omp_threads"]) if raw.get("omp_threads") is not None else None),
    )
