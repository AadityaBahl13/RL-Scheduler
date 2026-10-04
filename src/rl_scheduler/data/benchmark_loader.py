"""Benchmark parsing and synthetic revenue/deadline generation for the scheduler."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation


def _read_int_tokens(text: str) -> List[int]:
    return [int(value) for value in re.findall(r"-?\d+", text)]


def parse_job_shop_text(text: str, name: str = "benchmark") -> JobShopInstance:
    """Parse a compact job-shop instance from a benchmark text file.

    Supports two common benchmark layouts:

    1. A header line with ``num_jobs num_machines`` followed by job rows.
       Each row contains either ``machine_id processing_time`` pairs or processing
       times only, in which case machine ids are inferred as 0..m-1.
    2. A plain matrix of processing times with one row per job and one entry per
       machine, which is common in OR-Library-like files.
    """
    cleaned_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not cleaned_lines:
        raise ValueError("Benchmark text is empty.")

    first_tokens = _read_int_tokens(cleaned_lines[0])
    if len(first_tokens) < 2:
        raise ValueError(
            f"Expected a benchmark header with num_jobs and num_machines: {cleaned_lines[0]!r}"
        )

    num_jobs, num_machines = first_tokens[:2]
    remaining_tokens: List[int] = []
    for line in cleaned_lines[1:]:
        remaining_tokens.extend(_read_int_tokens(line))

    if num_jobs <= 0 or num_machines <= 0:
        raise ValueError(
            f"Invalid job-shop dimensions: {num_jobs} jobs, {num_machines} machines."
        )

    jobs: List[Job] = []
    token_index = 0
    if len(remaining_tokens) == num_jobs * num_machines * 3:
        jobs_by_id = {job_id: [] for job_id in range(num_jobs)}
        for _ in range(num_jobs * num_machines):
            if token_index + 2 >= len(remaining_tokens):
                raise ValueError("Incomplete job/machine/time triplet encountered.")
            job_id = int(remaining_tokens[token_index])
            machine_id = int(remaining_tokens[token_index + 1])
            processing_time = int(remaining_tokens[token_index + 2])
            token_index += 3
            jobs_by_id.setdefault(job_id, []).append(
                Operation(
                    machine_id=machine_id,
                    processing_time=processing_time,
                    order=len(jobs_by_id[job_id]),
                )
            )

        for job_id in range(num_jobs):
            jobs.append(Job(job_id=job_id, operations=jobs_by_id.get(job_id, [])))
        return JobShopInstance(name=name, jobs=jobs, num_machines=num_machines)

    if len(remaining_tokens) >= num_jobs * num_machines * 2:
        for job_id in range(num_jobs):
            operations: List[Operation] = []
            for op_index in range(num_machines):
                if token_index + 1 >= len(remaining_tokens):
                    raise ValueError(
                        f"Incomplete operation description at job {job_id}."
                    )
                machine_id = int(remaining_tokens[token_index])
                processing_time = int(remaining_tokens[token_index + 1])
                token_index += 2
                operations.append(
                    Operation(
                        machine_id=machine_id,
                        processing_time=processing_time,
                        order=op_index,
                    )
                )
            jobs.append(Job(job_id=job_id, operations=operations))
        return JobShopInstance(name=name, jobs=jobs, num_machines=num_machines)

    if len(remaining_tokens) >= num_jobs * num_machines:
        for job_id in range(num_jobs):
            operations: List[Operation] = []
            for op_index in range(num_machines):
                if token_index >= len(remaining_tokens):
                    raise ValueError(f"Incomplete matrix row at job {job_id}.")
                processing_time = int(remaining_tokens[token_index])
                token_index += 1
                operations.append(
                    Operation(
                        machine_id=op_index,
                        processing_time=processing_time,
                        order=op_index,
                    )
                )
            jobs.append(Job(job_id=job_id, operations=operations))
        return JobShopInstance(name=name, jobs=jobs, num_machines=num_machines)

    raise ValueError(
        "Benchmark text does not match the expected job-shop format. "
        "Expected either machine/processing pairs or a processing-time matrix."
    )


def inject_synthetic_job_values(
    instance: JobShopInstance,
    seed: int = 0,
    revenue_multiplier: float = 4.0,
    deadline_buffer: int = 3,
) -> JobShopInstance:
    """Attach synthetic revenue, deadline, and lateness-penalty values to a benchmark instance."""
    rng = np.random.default_rng(seed)

    for job in instance.jobs:
        workload = job.total_processing_time
        job.revenue = float(workload * rng.uniform(2.0, revenue_multiplier) + 20.0)
        job.deadline = int(
            workload + rng.integers(1, max(2, workload + deadline_buffer + 1))
        )
        job.lateness_penalty = float(rng.uniform(1.5, 6.0))
        job.release_time = 0

    return instance


def create_demo_instance() -> JobShopInstance:
    """Create a compact deterministic instance for unit tests and smoke checks."""
    jobs = [
        Job(
            job_id=0,
            operations=[
                Operation(machine_id=0, processing_time=3, order=0),
                Operation(machine_id=1, processing_time=2, order=1),
            ],
            revenue=50.0,
            deadline=8,
            lateness_penalty=10.0,
        ),
        Job(
            job_id=1,
            operations=[
                Operation(machine_id=1, processing_time=4, order=0),
                Operation(machine_id=0, processing_time=2, order=1),
            ],
            revenue=65.0,
            deadline=10,
            lateness_penalty=12.0,
        ),
        Job(
            job_id=2,
            operations=[
                Operation(machine_id=0, processing_time=2, order=0),
                Operation(machine_id=1, processing_time=3, order=1),
            ],
            revenue=60.0,
            deadline=9,
            lateness_penalty=11.0,
        ),
    ]
    return JobShopInstance(name="demo_3x2", jobs=jobs, num_machines=2)


def _candidate_benchmark_files(data_dir: str | Path | None = None) -> List[Path]:
    search_roots: List[Path] = []
    if data_dir is not None:
        search_roots.append(Path(data_dir).expanduser())

    project_root = Path(__file__).resolve().parents[3]
    search_roots.extend(
        [
            project_root / "data" / "benchmarks",
            project_root / "benchmarks",
            project_root / "datasets",
        ]
    )

    files: List[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in ("*.txt", "*.dat", "*.csv"):
            for path in root.glob(pattern):
                normalized = path.resolve()
                if normalized not in seen:
                    files.append(path)
                    seen.add(normalized)
    return files


def load_benchmark_instances(
    data_dir: str | Path | None = None,
) -> List[Dict[str, Any]]:
    """Load benchmark instances from local files when present; otherwise use the demo instance."""
    benchmarks: List[Dict[str, Any]] = []
    for path in _candidate_benchmark_files(data_dir):
        try:
            text = path.read_text(encoding="utf-8")
            instance = parse_job_shop_text(text, name=path.stem)
            instance = inject_synthetic_job_values(
                instance, seed=abs(hash(path.stem)) % 100000
            )
            benchmarks.append(
                {"name": instance.name, "source": str(path), "instance": instance}
            )
        except ValueError:
            continue

    if not benchmarks:
        demo = create_demo_instance()
        demo = inject_synthetic_job_values(demo, seed=42)
        return [{"name": demo.name, "source": "demo", "instance": demo}]

    return benchmarks
