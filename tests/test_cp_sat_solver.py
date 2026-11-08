"""Black-box tests for the CP-SAT makespan solver."""

import pytest

from rl_scheduler.data.benchmark_loader import load_benchmark_instances
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, JobShopSimulator, Operation
from rl_scheduler.solvers.cp_sat_solver import solve_min_makespan


def _assert_feasible(instance, result):
    assert result["status"] == "OPTIMAL"
    assert result["optimal"] is True
    assert result["makespan"] == max(item["end"] for item in result["schedule"])
    assert result["makespan"] >= instance.makespan_lower_bound()
    keys = [(item["start"], item["machine_id"]) for item in result["schedule"]]
    assert keys == sorted(keys)

    by_job = {}
    by_machine = {}
    for item in result["schedule"]:
        assert item["end"] - item["start"] == item["processing_time"]
        assert item["start"] >= 0
        by_job.setdefault(item["job_id"], []).append(item)
        by_machine.setdefault(item["machine_id"], []).append(item)

    assert sum(len(items) for items in by_job.values()) == sum(
        len(job.operations) for job in instance.jobs
    )
    for job in instance.jobs:
        operations = sorted(by_job[job.job_id], key=lambda item: item["operation_index"])
        previous_end = 0
        for item, operation in zip(operations, job.operations):
            assert item["machine_id"] == operation.machine_id
            assert item["processing_time"] == operation.processing_time
            assert item["start"] >= previous_end
            previous_end = item["end"]
    for items in by_machine.values():
        ordered = sorted(items, key=lambda item: item["start"])
        for left, right in zip(ordered, ordered[1:]):
            assert right["start"] >= left["end"]


def test_parallel_jobs_finish_when_the_longer_one_finishes():
    instance = JobShopInstance(
        name="parallel",
        num_machines=2,
        jobs=[
            Job(0, [Operation(0, 4, 0)]),
            Job(1, [Operation(1, 6, 0)]),
        ],
    )

    result = solve_min_makespan(instance)

    _assert_feasible(instance, result)
    assert result["makespan"] == 6


def test_one_machine_makespan_is_the_sum_of_the_operations():
    instance = JobShopInstance(
        name="single-machine",
        num_machines=1,
        jobs=[
            Job(0, [Operation(0, 4, 0)]),
            Job(1, [Operation(0, 6, 0)]),
        ],
    )

    result = solve_min_makespan(instance)

    _assert_feasible(instance, result)
    assert result["makespan"] == 10


def test_a_jobs_second_operation_waits_for_its_first():
    instance = JobShopInstance(
        name="chain",
        num_machines=2,
        jobs=[Job(0, [Operation(0, 3, 0), Operation(1, 4, 1)])],
    )

    result = solve_min_makespan(instance)

    _assert_feasible(instance, result)
    assert result["makespan"] == 7
    second = next(item for item in result["schedule"] if item["operation_index"] == 1)
    assert second["start"] == 3


def test_optimal_makespan_can_belong_to_schedules_with_different_rewards():
    instance = JobShopInstance(
        name="same-length",
        num_machines=1,
        jobs=[
            Job(0, [Operation(0, 5, 0)], revenue=100, deadline=5, lateness_penalty=10),
            Job(1, [Operation(0, 5, 0)], revenue=10, deadline=5, lateness_penalty=1),
        ],
    )

    result = solve_min_makespan(instance)
    rewards = []
    for order in ([0, 1], [1, 0]):
        simulator = JobShopSimulator(instance)
        for action in order:
            simulator.step(action)
        assert simulator.makespan == result["makespan"]
        rewards.append(simulator.total_reward)

    _assert_feasible(instance, result)
    assert result["makespan"] == 10
    assert rewards == pytest.approx([105, 60])


def test_bundled_demos_have_optimal_makespan_11(demo_data_dir):
    benchmarks = load_benchmark_instances(demo_data_dir)

    assert {item["name"] for item in benchmarks} == {"or_library_demo", "taillard_demo"}
    for benchmark in benchmarks:
        result = solve_min_makespan(benchmark["instance"])
        _assert_feasible(benchmark["instance"], result)
        assert result["makespan"] == 11


@pytest.mark.parametrize("time_limit", [0, -1])
def test_non_positive_time_limit_is_rejected(time_limit):
    instance = JobShopInstance(
        name="one",
        num_machines=1,
        jobs=[Job(0, [Operation(0, 2, 0)])],
    )

    with pytest.raises(ValueError, match="time_limit_seconds"):
        solve_min_makespan(instance, time_limit_seconds=time_limit)


def test_zero_work_is_rejected():
    instance = JobShopInstance(
        name="zero",
        num_machines=1,
        jobs=[Job(0, [Operation(0, 0, 0)])],
    )

    with pytest.raises(ValueError, match="processing time"):
        solve_min_makespan(instance)
