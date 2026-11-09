"""Shared fixtures and schedule validation for the test suite."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rl_scheduler.simulator.job_shop import JobShopSimulator


def assert_feasible_schedule(simulator: JobShopSimulator) -> None:
    """Check that a finished schedule respects machine capacity and job precedence."""
    instance = simulator.instance
    by_machine = {m: [] for m in range(instance.num_machines)}
    by_job = {job.job_id: [] for job in instance.jobs}
    for entry in simulator.history:
        by_machine[entry["machine_id"]].append((entry["start_time"], entry["finish_time"]))
        by_job[entry["job_id"]].append(entry)

    for intervals in by_machine.values():
        intervals.sort()
        for (_, end), (start, _) in zip(intervals, intervals[1:]):
            assert start >= end, f"machine overlap: {intervals}"

    for job in instance.jobs:
        entries = sorted(by_job[job.job_id], key=lambda e: e["operation_index"])
        assert len(entries) == len(job.operations)
        previous_end = job.release_time
        for entry, operation in zip(entries, job.operations):
            assert entry["machine_id"] == operation.machine_id
            assert entry["finish_time"] - entry["start_time"] == operation.processing_time
            assert entry["start_time"] >= previous_end
            previous_end = entry["finish_time"]


BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "data" / "benchmarks"


@pytest.fixture
def demo_data_dir(tmp_path):
    """A data directory holding only the two 3x3 demo files (optimal makespan 11).

    Tests that pin exact numbers use this so they keep passing as more benchmark
    files are added to ``data/benchmarks``.
    """
    data_dir = tmp_path / "demo_benchmarks"
    data_dir.mkdir()
    for name in ("or_library_demo.txt", "taillard_demo.txt"):
        shutil.copy(BENCHMARK_DIR / name, data_dir / name)
    return data_dir


@pytest.fixture
def run_module(tmp_path):
    """Exercise a real module CLI from outside the repository, with isolated outputs."""
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root / "src")

    def run(module, *arguments):
        return subprocess.run(
            [sys.executable, "-m", module, *map(str, arguments)],
            cwd=tmp_path, env=environment, capture_output=True, text=True,
            timeout=60, check=False,
        )

    return run
