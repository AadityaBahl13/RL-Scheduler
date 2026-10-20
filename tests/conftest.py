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
