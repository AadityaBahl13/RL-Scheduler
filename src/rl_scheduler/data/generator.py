"""Random job-shop instance generation following Taillard (1993).

Taillard's procedure draws every processing time uniformly from ``[1, 99]`` and
gives each job a random machine order (a uniform random permutation built with
Fisher-Yates swaps). Both streams come from a Lehmer / Park-Miller linear
congruential generator, so a ``(time_seed, machine_seed)`` pair fully determines
an instance; :func:`generate_taillard_instance` with the published seeds
reproduces the ``ta`` benchmarks exactly.

:func:`generate_instances` builds many training instances of one size, with
the same synthetic revenue / deadline / lateness-penalty values used for the
benchmarks, so a policy can be trained on generated data and tested on the
published sets.

Command line::

    python -m rl_scheduler.data.generator --jobs 6 --machines 6 --count 100 \\
        --seed 0 --out data/generated/6x6
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from rl_scheduler.data.benchmark_loader import inject_synthetic_job_values
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation

_LCG_A = 16807
_LCG_B = 127773
_LCG_C = 2836
_LCG_M = 2**31 - 1


class TaillardLCG:
    """Taillard's ``unif`` generator (Park-Miller minimal standard, Schrage's method)."""

    def __init__(self, seed: int):
        if not 0 < seed < _LCG_M:
            raise ValueError(f"seed must be in (0, 2^31 - 1), got {seed}.")
        self.state = seed

    def unif(self, low: int, high: int) -> int:
        """Integer uniformly distributed on ``[low, high]``."""
        k = self.state // _LCG_B
        self.state = _LCG_A * (self.state % _LCG_B) - k * _LCG_C
        if self.state < 0:
            self.state += _LCG_M
        return low + int((self.state / _LCG_M) * (high - low + 1))


def _instance_from_matrices(
    name: str, times: List[List[int]], machines: List[List[int]], num_machines: int
) -> JobShopInstance:
    jobs = [
        Job(
            job_id=job_id,
            operations=[
                Operation(machine_id=machine, processing_time=time, order=order)
                for order, (machine, time) in enumerate(zip(machine_row, time_row))
            ],
        )
        for job_id, (time_row, machine_row) in enumerate(zip(times, machines))
    ]
    return JobShopInstance(name=name, jobs=jobs, num_machines=num_machines)


def generate_taillard_instance(
    num_jobs: int,
    num_machines: int,
    time_seed: int,
    machine_seed: int,
    name: str | None = None,
    low: int = 1,
    high: int = 99,
) -> JobShopInstance:
    """Generate an instance exactly as in Taillard's paper (machine ids 0-indexed)."""
    _check_size(num_jobs, num_machines, low, high)
    time_rng = TaillardLCG(time_seed)
    machine_rng = TaillardLCG(machine_seed)

    times = [[time_rng.unif(low, high) for _ in range(num_machines)] for _ in range(num_jobs)]
    machines = []
    for _ in range(num_jobs):
        order = list(range(num_machines))
        for j in range(num_machines):
            k = machine_rng.unif(j, num_machines - 1)
            order[j], order[k] = order[k], order[j]
        machines.append(order)

    name = name or f"taillard_{num_jobs}x{num_machines}_{time_seed}_{machine_seed}"
    return _instance_from_matrices(name, times, machines, num_machines)


def generate_instance(
    num_jobs: int,
    num_machines: int,
    seed: int,
    name: str | None = None,
    low: int = 1,
    high: int = 99,
    with_values: bool = True,
    deadline_tightness: float = 0.5,
) -> JobShopInstance:
    """One Taillard-style instance from a single integer seed.

    The two LCG seeds are drawn from ``numpy.random.default_rng(seed)``. When
    ``with_values`` is true, synthetic revenue, deadlines and lateness penalties
    are added with :func:`inject_synthetic_job_values` (seeded by ``seed``).
    """
    rng = np.random.default_rng(seed)
    time_seed, machine_seed = (int(s) for s in rng.integers(1, _LCG_M, size=2))
    instance = generate_taillard_instance(
        num_jobs,
        num_machines,
        time_seed,
        machine_seed,
        name=name or f"gen_{num_jobs}x{num_machines}_{seed}",
        low=low,
        high=high,
    )
    if with_values:
        instance = inject_synthetic_job_values(
            instance, seed=seed, deadline_tightness=deadline_tightness
        )
    return instance


def generate_instances(
    count: int,
    num_jobs: int,
    num_machines: int,
    seed: int = 0,
    **kwargs,
) -> List[JobShopInstance]:
    """``count`` independent instances of one size; instance ``i`` uses seed ``seed + i``.

    Using consecutive seeds keeps train/validation/test splits disjoint when
    they are given non-overlapping seed ranges.
    """
    if count < 1:
        raise ValueError("count must be at least 1.")
    return [generate_instance(num_jobs, num_machines, seed + i, **kwargs) for i in range(count)]


def format_or_library(instance: JobShopInstance) -> str:
    """Serialize ``instance`` in OR-Library ``machine time`` pair format.

    Only the routing and processing times are written; synthetic values are
    regenerated from the file name by ``load_benchmark_instances``.
    """
    if len({len(job.operations) for job in instance.jobs}) != 1:
        raise ValueError("OR-Library format needs the same number of operations per job.")
    lines = [f"# instance {instance.name}", f"{instance.num_jobs} {instance.num_machines}"]
    for job in instance.jobs:
        lines.append(
            " ".join(f"{op.machine_id} {op.processing_time}" for op in job.operations)
        )
    return "\n".join(lines) + "\n"


def write_instances(instances: List[JobShopInstance], out_dir: str | Path) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for instance in instances:
        path = out_dir / f"{instance.name}.txt"
        path.write_text(format_or_library(instance), encoding="utf-8")
        paths.append(path)
    return paths


def _check_size(num_jobs: int, num_machines: int, low: int, high: int) -> None:
    if num_jobs < 1 or num_machines < 1:
        raise ValueError("num_jobs and num_machines must be positive.")
    if not 0 <= low <= high:
        raise ValueError(f"need 0 <= low <= high, got low={low}, high={high}.")


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--machines", type=int, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    instances = generate_instances(
        args.count, args.jobs, args.machines, seed=args.seed, with_values=False
    )
    paths = write_instances(instances, args.out)
    print(f"Wrote {len(paths)} instances to {args.out}")


if __name__ == "__main__":
    main()
