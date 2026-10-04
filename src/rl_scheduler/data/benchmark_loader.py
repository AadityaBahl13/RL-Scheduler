"""Benchmark and demo-instance loading helpers."""

from __future__ import annotations

from typing import Any, Dict, List

from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation


def create_demo_instance() -> JobShopInstance:
    """Create a compact job-shop instance for the initial simulator milestone.

    This is intentionally small and deterministic so it can be used to unit-test
    state transitions, valid-action masking, and scheduling logic before we add
    OR-Library and Taillard data loading.
    """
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


def load_benchmark_instances() -> List[Dict[str, Any]]:
    """Return a list of benchmark instances for the current milestone.

    The project will later replace this stub with loaders for OR-Library and
    Taillard files. For now it exposes a demo instance and a common structure for
    additional benchmarks.
    """
    return [{"name": "demo_3x2", "instance": create_demo_instance()}]
