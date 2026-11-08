"""Exact job-shop models using OR-Tools CP-SAT.

Two objectives are supported:

- :func:`solve_min_makespan` minimizes the makespan, which can be checked
  against published optimal / best-known values.
- :func:`solve_min_weighted_tardiness` minimizes total weighted tardiness
  ``sum_j lateness_penalty_j * max(0, C_j - deadline_j)``. Every job is always
  completed, so total revenue is a constant and this is equivalent to
  maximizing the project's revenue objective
  ``sum_j revenue_j - weighted tardiness``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ortools.sat.python import cp_model

from rl_scheduler.simulator.job_shop import JobShopInstance

Key = Tuple[int, int]


@dataclass
class _JobShopModel:
    model: cp_model.CpModel
    starts: Dict[Key, cp_model.IntVar]
    ends: Dict[Key, cp_model.IntVar]
    job_ends: Dict[int, cp_model.IntVar]
    horizon: int


def _build_model(instance: JobShopInstance) -> _JobShopModel:
    """Variables plus precedence, release-time and no-overlap constraints."""
    horizon = max(job.release_time for job in instance.jobs) + sum(
        op.processing_time for job in instance.jobs for op in job.operations
    )
    if horizon <= 0:
        raise ValueError("Total processing time must be positive.")

    model = cp_model.CpModel()
    starts: Dict[Key, cp_model.IntVar] = {}
    ends: Dict[Key, cp_model.IntVar] = {}
    intervals_by_machine: Dict[int, list] = {m: [] for m in range(instance.num_machines)}

    for job in instance.jobs:
        for operation_index, operation in enumerate(job.operations):
            key = (job.job_id, operation_index)
            start = model.new_int_var(0, horizon, f"start_{key}")
            end = model.new_int_var(0, horizon, f"end_{key}")
            interval = model.new_interval_var(
                start, operation.processing_time, end, f"interval_{key}"
            )
            starts[key] = start
            ends[key] = end
            intervals_by_machine[operation.machine_id].append(interval)

            if operation_index == 0:
                model.add(start >= job.release_time)
            else:
                model.add(start >= ends[(job.job_id, operation_index - 1)])

    for intervals in intervals_by_machine.values():
        model.add_no_overlap(intervals)

    job_ends = {job.job_id: ends[(job.job_id, len(job.operations) - 1)] for job in instance.jobs}
    return _JobShopModel(model, starts, ends, job_ends, horizon)


def _solve(model: cp_model.CpModel, time_limit_seconds: float, workers: int):
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    if workers > 0:
        solver.parameters.num_workers = workers
    status = solver.solve(model)
    return solver, status


def _extract_schedule(
    instance: JobShopInstance, built: _JobShopModel, solver: cp_model.CpSolver
) -> List[dict]:
    schedule = []
    for job in instance.jobs:
        for operation_index, operation in enumerate(job.operations):
            key = (job.job_id, operation_index)
            schedule.append(
                {
                    "job_id": job.job_id,
                    "operation_index": operation_index,
                    "machine_id": operation.machine_id,
                    "start": solver.value(built.starts[key]),
                    "end": solver.value(built.ends[key]),
                    "processing_time": operation.processing_time,
                }
            )
    schedule.sort(key=lambda item: (item["start"], item["machine_id"]))
    return schedule


def schedule_metrics(instance: JobShopInstance, completion_times: Dict[int, int]) -> dict:
    """Makespan, tardiness and revenue objective of a schedule's job completion times."""
    tardiness = {
        job.job_id: max(0, completion_times[job.job_id] - job.deadline) for job in instance.jobs
    }
    weighted = sum(job.lateness_penalty * tardiness[job.job_id] for job in instance.jobs)
    revenue = sum(job.revenue for job in instance.jobs)
    return {
        "makespan": max(completion_times.values()),
        "total_tardiness": sum(tardiness.values()),
        "total_weighted_tardiness": float(weighted),
        "net_revenue": float(revenue - weighted),
    }


def solve_min_makespan(
    instance: JobShopInstance,
    time_limit_seconds: float = 30.0,
    workers: int = 0,
) -> dict:
    """Minimize makespan subject to job precedence and machine capacity."""
    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive.")

    built = _build_model(instance)
    makespan = built.model.new_int_var(0, built.horizon, "makespan")
    built.model.add_max_equality(makespan, list(built.job_ends.values()))
    built.model.minimize(makespan)

    solver, status = _solve(built.model, time_limit_seconds, workers)
    result = {
        "status": solver.status_name(status),
        "makespan": None,
        "schedule": [],
        "optimal": status == cp_model.OPTIMAL,
    }
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        result["makespan"] = solver.value(makespan)
        result["schedule"] = _extract_schedule(instance, built, solver)
    return result


def solve_min_weighted_tardiness(
    instance: JobShopInstance,
    time_limit_seconds: float = 30.0,
    penalty_scale: int = 1000,
    workers: int = 0,
) -> dict:
    """Minimize total weighted tardiness (= maximize revenue net of lateness penalties).

    CP-SAT needs integer coefficients, so each ``lateness_penalty`` is multiplied
    by ``penalty_scale`` and rounded. The returned objective values are recomputed
    from the schedule with the original float penalties. ``optimal`` means optimal
    for the scaled weights; with the default scale the rounding error is at most
    ``0.0005`` per unit of tardiness.
    """
    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive.")
    if penalty_scale < 1:
        raise ValueError("penalty_scale must be at least 1.")

    built = _build_model(instance)
    weighted_terms = []
    tardiness_vars = {}
    for job in instance.jobs:
        tardiness = built.model.new_int_var(0, built.horizon, f"tardiness_{job.job_id}")
        built.model.add_max_equality(tardiness, [0, built.job_ends[job.job_id] - job.deadline])
        tardiness_vars[job.job_id] = tardiness
        weight = int(round(job.lateness_penalty * penalty_scale))
        weighted_terms.append(weight * tardiness)
    built.model.minimize(sum(weighted_terms))

    solver, status = _solve(built.model, time_limit_seconds, workers)
    result = {
        "status": solver.status_name(status),
        "optimal": status == cp_model.OPTIMAL,
        "makespan": None,
        "total_tardiness": None,
        "total_weighted_tardiness": None,
        "net_revenue": None,
        "schedule": [],
    }
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        completion = {job_id: solver.value(end) for job_id, end in built.job_ends.items()}
        result.update(schedule_metrics(instance, completion))
        result["schedule"] = _extract_schedule(instance, built, solver)
    return result
