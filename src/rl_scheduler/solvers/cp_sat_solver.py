
"""Exact makespan optimization using OR-Tools CP-SAT."""

from ortools.sat.python import cp_model

from rl_scheduler.simulator.job_shop import JobShopInstance


def solve_min_makespan(
    instance: JobShopInstance,
    time_limit_seconds: float = 30.0,
) -> dict:
    """Minimize makespan subject to job precedence and machine capacity."""
    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive.")

    model = cp_model.CpModel()

    horizon = sum(
        op.processing_time
        for job in instance.jobs
        for op in job.operations
    )

    if horizon <= 0:
        raise ValueError("Total processing time must be positive.")

    starts = {}
    ends = {}
    intervals_by_machine = {
        machine_id: []
        for machine_id in range(instance.num_machines)
    }

    for job in instance.jobs:
        for operation_index, operation in enumerate(job.operations):
            key = (job.job_id, operation_index)
            duration = operation.processing_time

            start = model.new_int_var(0, horizon, f"start_{key}")
            end = model.new_int_var(0, horizon, f"end_{key}")

            interval = model.new_interval_var(
                start, duration, end, f"interval_{key}"
            )

            starts[key] = start
            ends[key] = end
            intervals_by_machine[operation.machine_id].append(interval)

            if operation_index > 0:
                previous_key = (job.job_id, operation_index - 1)
                model.add(start >= ends[previous_key])

    for intervals in intervals_by_machine.values():
        model.add_no_overlap(intervals)

    makespan = model.new_int_var(0, horizon, "makespan")
    for end in ends.values():
        model.add(makespan >= end)

    model.minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    status = solver.solve(model)

    result = {
        "status": solver.status_name(status),
        "makespan": None,
        "schedule": [],
        "optimal": status == cp_model.OPTIMAL,
    }

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        result["makespan"] = solver.value(makespan)

        for job in instance.jobs:
            for operation_index, operation in enumerate(job.operations):
                key = (job.job_id, operation_index)
                result["schedule"].append(
                    {
                        "job_id": job.job_id,
                        "operation_index": operation_index,
                        "machine_id": operation.machine_id,
                        "start": solver.value(starts[key]),
                        "end": solver.value(ends[key]),
                        "processing_time": operation.processing_time,
                    }
                )

        result["schedule"].sort(
            key=lambda item: (item["start"], item["machine_id"])
        )

    return result
