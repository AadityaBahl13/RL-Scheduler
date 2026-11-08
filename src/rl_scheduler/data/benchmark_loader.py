"""Benchmark parsing and synthetic revenue/deadline generation for the scheduler."""

from __future__ import annotations

import copy
import json
import re
import warnings
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation

_INT_LINE = re.compile(r"^-?\d+(\s+-?\d+)*$")


def _ints(line: str) -> List[int]:
    return [int(value) for value in line.split()]


def _is_int_line(line: str) -> bool:
    return bool(_INT_LINE.match(line))


def _build_instance(
    name: str, num_machines: int, rows: List[List[Tuple[int, int]]]
) -> JobShopInstance:
    jobs = [
        Job(
            job_id=job_id,
            operations=[
                Operation(machine_id=machine, processing_time=time, order=order)
                for order, (machine, time) in enumerate(ops)
            ],
        )
        for job_id, ops in enumerate(rows)
    ]
    return JobShopInstance(name=name, jobs=jobs, num_machines=num_machines)


def _parse_taillard(lines: List[str], name: str) -> JobShopInstance:
    """Taillard layout: a numeric header line, then ``Times`` and ``Machines`` matrices.

    Machine ids in Taillard files are 1-indexed.
    """
    lowered = [line.lower() for line in lines]
    times_at = lowered.index("times")
    machines_at = lowered.index("machines")
    header = next((line for line in lines[:times_at] if _is_int_line(line)), None)
    if header is None or len(_ints(header)) < 2:
        raise ValueError(f"{name!r}: missing Taillard 'num_jobs num_machines' header.")
    num_jobs, num_machines = _ints(header)[:2]

    def matrix(start: int) -> List[List[int]]:
        rows = []
        for line in lines[start + 1 :]:
            if not _is_int_line(line) or len(rows) == num_jobs:
                break
            rows.append(_ints(line))
        if len(rows) != num_jobs or any(len(row) != num_machines for row in rows):
            raise ValueError(f"{name!r}: malformed Taillard matrix.")
        return rows

    times = matrix(times_at)
    machines = matrix(machines_at)
    rows = [
        [(machine - 1, time) for machine, time in zip(machine_row, time_row)]
        for machine_row, time_row in zip(machines, times)
    ]
    return _build_instance(name, num_machines, rows)


def parse_job_shop_text(text: str, name: str = "benchmark") -> JobShopInstance:
    """Parse a job-shop instance from benchmark text.

    Supported layouts (lines starting with ``#`` are ignored):

    1. Taillard: a numeric header ``num_jobs num_machines ...`` followed by
       ``Times`` and ``Machines`` sections (machine ids 1-indexed).
    2. OR-Library / standard: the first all-numeric line is ``num_jobs num_machines``
       (any description lines before it are skipped), followed by numeric rows up
       to the next non-numeric line. The number of values picks the format:

       - ``2 * n * m``: ``machine_id processing_time`` pairs, one job per row
         (machine ids 0-indexed);
       - ``n * m``: processing-time matrix, machine ids inferred as 0..m-1;
       - ``3 * n * m``: ``job_id machine_id processing_time`` triplets.

    For multi-instance OR-Library files only the first instance is read.
    """
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        raise ValueError("Benchmark text is empty.")

    lowered = {line.lower() for line in lines}
    if "times" in lowered and "machines" in lowered:
        return _parse_taillard(lines, name)

    header_index = next(
        (i for i, line in enumerate(lines) if _is_int_line(line) and len(_ints(line)) >= 2),
        None,
    )
    if header_index is None:
        raise ValueError(f"{name!r}: no 'num_jobs num_machines' header line found.")
    num_jobs, num_machines = _ints(lines[header_index])[:2]
    if num_jobs <= 0 or num_machines <= 0:
        raise ValueError(
            f"Invalid job-shop dimensions: {num_jobs} jobs, {num_machines} machines."
        )

    tokens: List[int] = []
    for line in lines[header_index + 1 :]:
        if not _is_int_line(line):
            break
        tokens.extend(_ints(line))

    cells = num_jobs * num_machines
    if len(tokens) == 2 * cells:
        width = 2 * num_machines
        rows = []
        for job_id in range(num_jobs):
            row = tokens[job_id * width : (job_id + 1) * width]
            rows.append(list(zip(row[0::2], row[1::2])))
    elif len(tokens) == cells:
        rows = [
            list(enumerate(tokens[job_id * num_machines : (job_id + 1) * num_machines]))
            for job_id in range(num_jobs)
        ]
    elif len(tokens) == 3 * cells:
        rows = [[] for _ in range(num_jobs)]
        for i in range(0, len(tokens), 3):
            job_id, machine, time = tokens[i : i + 3]
            if not 0 <= job_id < num_jobs:
                raise ValueError(f"{name!r}: triplet references unknown job {job_id}.")
            rows[job_id].append((machine, time))
    else:
        raise ValueError(
            f"{name!r}: expected {cells}, {2 * cells} or {3 * cells} numbers after the "
            f"header for a {num_jobs}x{num_machines} instance, found {len(tokens)}."
        )

    return _build_instance(name, num_machines, rows)


def inject_synthetic_job_values(
    instance: JobShopInstance,
    seed: int = 0,
    revenue_multiplier: float = 4.0,
    deadline_tightness: float = 0.5,
    lateness_penalty_range: Tuple[float, float] = (1.5, 6.0),
) -> JobShopInstance:
    """Return a copy of ``instance`` with synthetic revenue, deadlines and penalties.

    - revenue = workload * U(2, revenue_multiplier) + 20
    - deadline = release + workload + U(0, deadline_tightness) * (LB - workload) + 1,
      where LB is the instance's makespan lower bound. Deadlines therefore scale
      with machine contention; smaller ``deadline_tightness`` means tighter deadlines.
    - lateness_penalty ~ U(*lateness_penalty_range)

    The input instance is not modified.
    """
    rng = np.random.default_rng(seed)
    instance = copy.deepcopy(instance)
    lower_bound = instance.makespan_lower_bound()

    for job in instance.jobs:
        workload = job.total_processing_time
        job.revenue = float(workload * rng.uniform(2.0, revenue_multiplier) + 20.0)
        slack = rng.uniform(0.0, deadline_tightness) * (lower_bound - workload)
        job.deadline = int(job.release_time + workload + round(slack) + 1)
        job.lateness_penalty = float(rng.uniform(*lateness_penalty_range))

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
    if data_dir is not None:
        search_roots = [Path(data_dir).expanduser()]
    else:
        project_root = Path(__file__).resolve().parents[3]
        search_roots = [
            project_root / "data" / "benchmarks",
            project_root / "benchmarks",
            project_root / "datasets",
        ]

    files: List[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in ("*.txt", "*.dat", "*.csv"):
            for path in sorted(root.glob(pattern)):
                normalized = path.resolve()
                if normalized not in seen:
                    files.append(path)
                    seen.add(normalized)
    return files


def stable_seed(name: str) -> int:
    """Deterministic per-name seed (``hash`` is randomized per Python process)."""
    return zlib.crc32(name.encode("utf-8")) % 100_000


def load_benchmark_instances(
    data_dir: str | Path | None = None,
) -> List[Dict[str, Any]]:
    """Load benchmark instances from local files; fall back to the demo instance.

    When ``data_dir`` is given only that directory is searched. Files that fail to
    parse are skipped with a warning rather than silently.
    """
    benchmarks: List[Dict[str, Any]] = []
    for path in _candidate_benchmark_files(data_dir):
        try:
            text = path.read_text(encoding="utf-8")
            instance = parse_job_shop_text(text, name=path.stem)
        except (ValueError, UnicodeDecodeError) as error:
            warnings.warn(f"Skipping benchmark {path}: {error}", stacklevel=2)
            continue
        instance = inject_synthetic_job_values(instance, seed=stable_seed(path.stem))
        benchmarks.append({"name": instance.name, "source": str(path), "instance": instance})

    
    if not benchmarks:
        demo = inject_synthetic_job_values(create_demo_instance(), seed=42)
        return [{"name": demo.name, "source": "demo", "instance": demo}]

    # Keep the original demo benchmarks first for existing tests.
    preferred_order = {"or_library_demo": 0, "taillard_demo": 1}
    benchmarks.sort(
        key=lambda benchmark: (
            preferred_order.get(benchmark["name"], 2),
            benchmark["name"],
        )
    )
    return benchmarks


def _default_best_known_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "best_known.json"


def load_best_known(path: str | Path | None = None) -> Dict[str, Dict[str, int]]:
    """Published optimal makespans and bounds, keyed by instance name.

    Each record has ``jobs`` and ``machines`` plus ``optimum`` when the optimum
    is known, otherwise ``lower_bound``/``upper_bound`` when published. Returns
    an empty dict if the file does not exist.
    """
    path = Path(path) if path is not None else _default_best_known_path()
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def best_known_makespan(name: str, table: Dict[str, Dict[str, int]] | None = None) -> int | None:
    """Optimum if known, else the best published upper bound, else ``None``."""
    record = (table if table is not None else load_best_known()).get(name)
    if record is None:
        return None
    return record.get("optimum", record.get("upper_bound"))
