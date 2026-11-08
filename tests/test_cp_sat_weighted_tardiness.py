"""Tests for the revenue-objective (min weighted tardiness) CP-SAT model."""

import itertools

import pytest

from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import create_demo_instance, load_benchmark_instances
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, JobShopSimulator, Operation
from rl_scheduler.solvers.cp_sat_solver import (
    schedule_metrics,
    solve_min_makespan,
    solve_min_weighted_tardiness,
)


def _brute_force_min_weighted_tardiness(instance):
    """Enumerate every dispatch order. With left-shift insertion these cover all
    active schedules, which always contain an optimum for a regular objective."""
    ops = [job.job_id for job in instance.jobs for _ in job.operations]
    best = float("inf")
    for order in set(itertools.permutations(ops)):
        simulator = JobShopSimulator(instance)
        for job_id in order:
            simulator.step(job_id)
        metrics = schedule_metrics(instance, simulator.job_completion_times)
        best = min(best, metrics["total_weighted_tardiness"])
    return best


def _assert_feasible(instance, schedule):
    by_machine = {}
    for job in instance.jobs:
        items = sorted(
            (s for s in schedule if s["job_id"] == job.job_id), key=lambda s: s["operation_index"]
        )
        previous = job.release_time
        for item, operation in zip(items, job.operations):
            assert item["machine_id"] == operation.machine_id
            assert item["end"] - item["start"] == operation.processing_time
            assert item["start"] >= previous
            previous = item["end"]
            by_machine.setdefault(item["machine_id"], []).append((item["start"], item["end"]))
    for intervals in by_machine.values():
        intervals.sort()
        for (_, end), (start, _) in zip(intervals, intervals[1:]):
            assert start >= end


def test_demo_matches_brute_force():
    instance = create_demo_instance()
    result = solve_min_weighted_tardiness(instance)

    assert result["optimal"]
    _assert_feasible(instance, result["schedule"])
    assert result["total_weighted_tardiness"] == pytest.approx(
        _brute_force_min_weighted_tardiness(instance)
    )
    revenue = sum(job.revenue for job in instance.jobs)
    assert result["net_revenue"] == pytest.approx(revenue - result["total_weighted_tardiness"])


def test_bundled_3x3_matches_brute_force(demo_data_dir):
    instance = load_benchmark_instances(demo_data_dir)[0]["instance"]
    result = solve_min_weighted_tardiness(instance)

    assert result["optimal"]
    _assert_feasible(instance, result["schedule"])
    assert result["total_weighted_tardiness"] == pytest.approx(
        _brute_force_min_weighted_tardiness(instance)
    )


def test_never_worse_than_any_dispatch_rule_or_the_makespan_optimum(demo_data_dir):
    for benchmark in load_benchmark_instances(demo_data_dir):
        instance = benchmark["instance"]
        best = solve_min_weighted_tardiness(instance)["total_weighted_tardiness"]

        for rule in DISPATCH_RULES.values():
            env = JobShopEnv(instance)
            run_episode(env, rule, seed=0)
            rule_wt = schedule_metrics(instance, env.simulator.job_completion_times)[
                "total_weighted_tardiness"
            ]
            assert best <= rule_wt + 1e-6

        makespan_schedule = solve_min_makespan(instance)["schedule"]
        completion = {}
        for item in makespan_schedule:
            completion[item["job_id"]] = max(completion.get(item["job_id"], 0), item["end"])
        assert best <= schedule_metrics(instance, completion)["total_weighted_tardiness"] + 1e-6


def test_loose_deadlines_give_zero_tardiness():
    instance = JobShopInstance(
        name="loose",
        num_machines=2,
        jobs=[
            Job(0, [Operation(0, 3, 0), Operation(1, 2, 1)], revenue=10, deadline=100, lateness_penalty=5),
            Job(1, [Operation(1, 4, 0), Operation(0, 1, 1)], revenue=20, deadline=100, lateness_penalty=5),
        ],
    )
    result = solve_min_weighted_tardiness(instance)
    assert result["total_weighted_tardiness"] == 0
    assert result["net_revenue"] == pytest.approx(30)


def test_heavier_penalty_job_goes_first_on_a_single_machine():
    # Both jobs are due at 2 on one machine; the 10x penalty job should not be late.
    instance = JobShopInstance(
        name="single",
        num_machines=1,
        jobs=[
            Job(0, [Operation(0, 2, 0)], revenue=0, deadline=2, lateness_penalty=1.0),
            Job(1, [Operation(0, 2, 0)], revenue=0, deadline=2, lateness_penalty=10.0),
        ],
    )
    result = solve_min_weighted_tardiness(instance)
    starts = {item["job_id"]: item["start"] for item in result["schedule"]}
    assert starts[1] == 0 and starts[0] == 2
    assert result["total_weighted_tardiness"] == pytest.approx(2.0)


def test_release_times_are_respected():
    instance = JobShopInstance(
        name="release",
        num_machines=1,
        jobs=[Job(0, [Operation(0, 2, 0)], deadline=3, lateness_penalty=1.0, release_time=5)],
    )
    result = solve_min_weighted_tardiness(instance)
    assert result["schedule"][0]["start"] >= 5
    assert result["total_tardiness"] == 4


@pytest.mark.parametrize("kwargs", [{"time_limit_seconds": 0}, {"penalty_scale": 0}])
def test_invalid_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        solve_min_weighted_tardiness(create_demo_instance(), **kwargs)
