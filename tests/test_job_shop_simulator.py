"""Black-box tests for dispatching jobs and scoring the resulting schedule."""

from itertools import permutations

import numpy as np
import pytest

from rl_scheduler.data.benchmark_loader import create_demo_instance
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, JobShopSimulator, Operation


def _single_job(processing_time, revenue, deadline, penalty):
    return JobShopInstance(
        name="single",
        num_machines=1,
        jobs=[
            Job(
                job_id=0,
                operations=[
                    Operation(machine_id=0, processing_time=processing_time, order=0)
                ],
                revenue=revenue,
                deadline=deadline,
                lateness_penalty=penalty,
            )
        ],
    )


def _run(instance, actions):
    simulator = JobShopSimulator(instance)
    result = None
    for action in actions:
        result = simulator.step(action)
    return simulator, result


def test_reset_opens_an_idle_shop_where_every_job_is_eligible():
    simulator = JobShopSimulator(create_demo_instance())

    observation = simulator.reset()

    assert observation["current_time"].tolist() == [0]
    assert simulator.done is False
    assert observation["machine_loads"].tolist() == [0, 0]
    assert observation["job_progress"].tolist() == [0, 0, 0]
    assert observation["remaining_work"].tolist() == [5, 6, 5]
    assert observation["valid_action_mask"].tolist() == [1, 1, 1]
    assert simulator.available_actions() == [0, 1, 2]
    assert simulator.total_reward == 0
    assert simulator.history == []


def test_dispatch_runs_the_next_operation_on_its_machine():
    simulator = JobShopSimulator(create_demo_instance())
    simulator.reset()

    observation, reward, done, info = simulator.step(2)

    assert done is False
    assert reward == pytest.approx(-0.02)
    assert info["job_id"] == 2
    assert info["machine_id"] == 0
    assert (info["start_time"], info["finish_time"]) == (0, 2)
    assert observation["current_time"].tolist() == pytest.approx([2])
    assert observation["machine_loads"].tolist() == pytest.approx([2, 0])
    assert observation["job_progress"].tolist() == pytest.approx([0, 0, 0.5])
    assert observation["remaining_work"].tolist() == pytest.approx([5, 6, 3])
    assert observation["valid_action_mask"].tolist() == [1, 1, 1]
    assert simulator.history == [info]


def test_job_is_paid_only_when_its_last_operation_finishes():
    instance = JobShopInstance(
        name="two-steps",
        num_machines=2,
        jobs=[
            Job(
                job_id=0,
                operations=[
                    Operation(machine_id=0, processing_time=3, order=0),
                    Operation(machine_id=1, processing_time=4, order=1),
                ],
                revenue=30,
                deadline=6,
                lateness_penalty=5,
            )
        ],
    )
    simulator = JobShopSimulator(instance)

    _, first_reward, first_done, first_info = simulator.step(0)
    assert first_done is False
    assert first_reward == pytest.approx(-0.03)
    assert first_info["machine_id"] == 0
    assert simulator.action_mask().tolist() == [1]

    observation, second_reward, second_done, second_info = simulator.step(0)
    assert second_done is True
    assert second_info["machine_id"] == 1
    assert (second_info["start_time"], second_info["finish_time"]) == (3, 7)
    assert second_info["tardiness"] == 1
    assert second_reward == pytest.approx(25)
    assert second_info["total_reward"] == pytest.approx(24.97)
    assert observation["job_progress"].tolist() == pytest.approx([1])
    assert observation["remaining_work"].tolist() == pytest.approx([0])
    assert observation["valid_action_mask"].tolist() == [0]
    assert simulator.available_actions() == []


@pytest.mark.parametrize(
    ("processing_time", "revenue", "deadline", "penalty", "expected_reward"),
    [
        pytest.param(4, 20, 4, 9, 20, id="on-time"),
        pytest.param(4, 20, 10, 9, 20, id="early"),
        pytest.param(4, 20, 1, 2, 14, id="late"),
        pytest.param(10, 10, 0, 2, -10, id="penalty-exceeds-revenue"),
    ],
)
def test_completed_job_earns_revenue_minus_lateness_penalty(
    processing_time, revenue, deadline, penalty, expected_reward
):
    _, (_, reward, done, info) = _run(
        _single_job(processing_time, revenue, deadline, penalty),
        [0],
    )

    assert done is True
    assert info["finish_time"] == processing_time
    assert info["tardiness"] == max(0, processing_time - deadline)
    assert reward == pytest.approx(expected_reward)
    assert info["total_reward"] == pytest.approx(expected_reward)


def test_running_the_valuable_job_before_it_is_late_scores_higher():
    instance = JobShopInstance(
        name="priority",
        num_machines=1,
        jobs=[
            Job(
                job_id=0,
                operations=[Operation(machine_id=0, processing_time=5, order=0)],
                revenue=100,
                deadline=5,
                lateness_penalty=10,
            ),
            Job(
                job_id=1,
                operations=[Operation(machine_id=0, processing_time=5, order=0)],
                revenue=10,
                deadline=5,
                lateness_penalty=1,
            ),
        ],
    )

    _, (_, _, _, valuable_first) = _run(instance, [0, 1])
    _, (_, _, _, valuable_second) = _run(instance, [1, 0])

    assert valuable_first["total_reward"] == pytest.approx(105)
    assert valuable_second["total_reward"] == pytest.approx(60)


def test_lowest_index_schedule_on_the_demo_shop_has_a_known_score():
    # With parallel machines, the lowest-index order finishes at makespan 12:
    # job 0 on time (+50), job 1 one minute late (+53), job 2 three minutes late (+27).
    # The three unfinished steps pay 0.01 per time unit.
    simulator, (observation, _, done, info) = _run(create_demo_instance(), [0, 0, 1, 1, 2, 2])

    assert done is True
    assert info["makespan"] == 12
    assert [entry["machine_id"] for entry in simulator.history] == [0, 1, 1, 0, 0, 1]
    assert [entry["start_time"] for entry in simulator.history] == [0, 3, 5, 9, 3, 9]
    assert [entry["reward"] for entry in simulator.history] == pytest.approx(
        [-0.03, 50, -0.04, 53, -0.02, 27]
    )
    assert observation["valid_action_mask"].tolist() == [0, 0, 0]
    assert info["total_reward"] == pytest.approx(129.91)


def test_illegal_action_is_rejected_and_leaves_the_shop_unchanged():
    simulator = JobShopSimulator(create_demo_instance())
    before = simulator.reset()

    with pytest.raises(ValueError, match="not valid"):
        simulator.step(3)

    after = simulator.observation()
    assert after["current_time"].tolist() == before["current_time"].tolist()
    np.testing.assert_array_equal(after["machine_loads"], before["machine_loads"])
    np.testing.assert_array_equal(after["job_progress"], before["job_progress"])
    np.testing.assert_array_equal(after["remaining_work"], before["remaining_work"])
    np.testing.assert_array_equal(after["valid_action_mask"], before["valid_action_mask"])
    assert simulator.total_reward == 0
    assert simulator.history == []

    finished_job = JobShopSimulator(create_demo_instance())
    finished_job.step(0)
    finished_job.step(0)
    makespan = finished_job.makespan
    with pytest.raises(ValueError, match="not valid"):
        finished_job.step(0)
    assert finished_job.makespan == makespan
    assert finished_job.action_mask().tolist() == [0, 1, 1]


def test_every_legal_demo_schedule_finishes_and_order_changes_the_score():
    instance = create_demo_instance()
    choices = [job.job_id for job in instance.jobs for _ in job.operations]
    scores = []

    for order in set(permutations(choices)):
        simulator = JobShopSimulator(instance)
        seen = {job.job_id: [] for job in instance.jobs}
        done = False
        for index, action in enumerate(order):
            _, _, done, info = simulator.step(action)
            duration = info["finish_time"] - info["start_time"]
            seen[action].append((info["machine_id"], duration))
            if index < len(order) - 1:
                assert done is False
        assert done is True
        assert simulator.action_mask().tolist() == [0, 0, 0]
        for job in instance.jobs:
            assert seen[job.job_id] == [
                (operation.machine_id, operation.processing_time) for operation in job.operations
            ]
        scores.append(simulator.total_reward)

    assert max(scores) > min(scores)


def test_reset_clears_a_finished_episode():
    simulator = JobShopSimulator(create_demo_instance())
    simulator.step(0)
    simulator.step(0)

    observation = simulator.reset()

    assert observation["current_time"].tolist() == [0]
    assert simulator.done is False
    assert observation["job_progress"].tolist() == [0, 0, 0]
    assert observation["valid_action_mask"].tolist() == [1, 1, 1]
    assert simulator.total_reward == 0
    assert simulator.history == []


def test_separate_simulators_do_not_share_progress():
    left = JobShopSimulator(create_demo_instance())
    right = JobShopSimulator(create_demo_instance())

    left.step(0)

    assert left.makespan == 3
    assert right.makespan == 0
    assert right.action_mask().tolist() == [1, 1, 1]
