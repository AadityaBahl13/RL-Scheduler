import itertools

import pytest

from conftest import assert_feasible_schedule
from rl_scheduler.data.benchmark_loader import create_demo_instance, load_benchmark_instances
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, JobShopSimulator, Operation


def _two_independent_jobs() -> JobShopInstance:
    return JobShopInstance(
        name="parallel",
        jobs=[
            Job(0, [Operation(0, 5, 0)], revenue=10, deadline=5),
            Job(1, [Operation(1, 5, 0)], revenue=10, deadline=5),
        ],
        num_machines=2,
    )


def test_operations_on_different_machines_run_in_parallel():
    simulator = JobShopSimulator(_two_independent_jobs())
    simulator.step(0)
    _, _, done, info = simulator.step(1)

    assert info["start_time"] == 0
    assert done
    assert simulator.makespan == 5
    assert simulator.total_tardiness == 0


def test_job_precedence_is_respected():
    simulator = JobShopSimulator(create_demo_instance())
    simulator.step(0)  # job 0 op 0 on machine 0: [0, 3)
    _, _, _, info = simulator.step(0)  # job 0 op 1 on machine 1 must wait for op 0

    assert info["start_time"] == 3
    assert info["finish_time"] == 5


def test_insertion_fills_idle_gap():
    instance = JobShopInstance(
        name="gap",
        jobs=[
            Job(0, [Operation(0, 4, 0), Operation(1, 2, 1)]),
            Job(1, [Operation(1, 3, 0)]),
        ],
        num_machines=2,
    )
    with_insertion = JobShopSimulator(instance, insertion=True)
    with_insertion.step(0)
    with_insertion.step(0)  # machine 1 busy [4, 6), idle [0, 4)
    _, _, _, info = with_insertion.step(1)
    assert info["start_time"] == 0

    without_insertion = JobShopSimulator(instance, insertion=False)
    without_insertion.step(0)
    without_insertion.step(0)
    _, _, _, info = without_insertion.step(1)
    assert info["start_time"] == 6


def test_release_time_delays_first_operation():
    instance = JobShopInstance(
        name="release", jobs=[Job(0, [Operation(0, 2, 0)], release_time=7)], num_machines=1
    )
    _, _, _, info = JobShopSimulator(instance).step(0)
    assert info["start_time"] == 7


def test_step_rewards_sum_to_total_reward():
    simulator = JobShopSimulator(create_demo_instance())
    rewards = []
    while not simulator.done:
        _, reward, _, _ = simulator.step(simulator.available_actions()[0])
        rewards.append(reward)

    assert sum(rewards) == pytest.approx(simulator.total_reward)
    assert any(reward < 0 for reward in rewards)  # intermediate step penalties are visible


def test_completion_reward_subtracts_lateness_penalty():
    instance = JobShopInstance(
        name="late",
        jobs=[Job(0, [Operation(0, 10, 0)], revenue=100, deadline=4, lateness_penalty=3)],
        num_machines=1,
    )
    _, reward, _, info = JobShopSimulator(instance).step(0)
    assert info["tardiness"] == 6
    assert reward == pytest.approx(100 - 6 * 3)


def test_invalid_action_raises():
    simulator = JobShopSimulator(_two_independent_jobs())
    simulator.step(0)
    with pytest.raises(ValueError):
        simulator.step(0)


def test_reset_clears_state():
    simulator = JobShopSimulator(create_demo_instance())
    simulator.step(0)
    simulator.reset()
    assert simulator.current_time == 0
    assert simulator.history == []
    assert simulator.available_actions() == [0, 1, 2]


@pytest.mark.parametrize("insertion", [True, False])
def test_every_dispatch_order_is_feasible_and_optimum_is_found(insertion):
    instance = load_benchmark_instances()[0]["instance"]  # 3x3 demo, optimum 11
    best = None
    for order in set(itertools.permutations([0, 0, 0, 1, 1, 1, 2, 2, 2])):
        simulator = JobShopSimulator(instance, insertion=insertion)
        for action in order:
            simulator.step(action)
        assert_feasible_schedule(simulator)
        best = simulator.makespan if best is None else min(best, simulator.makespan)

    assert instance.makespan_lower_bound() == 10
    assert best == 11


@pytest.mark.parametrize(
    "jobs, num_machines",
    [
        ([Job(1, [Operation(0, 1, 0)])], 1),  # ids must start at 0
        ([Job(0, [Operation(2, 1, 0)])], 2),  # machine out of range
        ([Job(0, [])], 1),  # empty job
        ([Job(0, [Operation(0, -1, 0)])], 1),  # negative time
        ([], 1),  # no jobs
    ],
)
def test_invalid_instances_are_rejected(jobs, num_machines):
    with pytest.raises(ValueError):
        JobShopInstance(name="bad", jobs=jobs, num_machines=num_machines)
