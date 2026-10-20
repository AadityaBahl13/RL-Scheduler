"""Black-box tests for the Gymnasium scheduling environment."""

import gymnasium as gym
import numpy as np
import pytest

from rl_scheduler.data.benchmark_loader import create_demo_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, JobShopSimulator, Operation


def _play_lowest_index(env):
    observation, info = env.reset()
    rewards = []
    terminated = False
    truncated = False
    for _ in range(sum(len(job.operations) for job in env.instance.jobs) + 1):
        eligible = np.flatnonzero(observation["valid_action_mask"])
        if len(eligible) == 0:
            break
        observation, reward, terminated, truncated, info = env.step(int(eligible[0]))
        rewards.append(reward)
        if terminated:
            break
    return observation, rewards, terminated, truncated, info


def test_default_environment_wraps_the_demo_shop():
    env = JobShopEnv()

    assert isinstance(env, gym.Env)
    assert env.instance.name == "demo_3x2"
    assert env.action_space.n == 3
    assert env.action_space.contains(0)
    assert env.action_space.contains(2)
    assert not env.action_space.contains(3)
    assert env.observation_space["current_time"].shape == (1,)
    assert env.observation_space["machine_loads"].shape == (2,)
    assert env.observation_space["job_progress"].shape == (3,)
    assert env.observation_space["remaining_work"].shape == (3,)
    assert env.observation_space["valid_action_mask"].shape == (3,)


def test_custom_instance_sets_the_action_and_observation_size():
    instance = JobShopInstance(
        name="tiny",
        num_machines=3,
        jobs=[
            Job(
                job_id=0,
                operations=[Operation(machine_id=0, processing_time=1, order=0)],
                revenue=5,
                deadline=4,
                lateness_penalty=1,
            ),
            Job(
                job_id=1,
                operations=[Operation(machine_id=2, processing_time=2, order=0)],
                revenue=8,
                deadline=4,
                lateness_penalty=1,
            ),
        ],
    )

    env = JobShopEnv(instance)

    assert env.action_space.n == 2
    assert env.observation_space["machine_loads"].shape == (3,)
    assert env.observation_space["valid_action_mask"].shape == (2,)
    observation, info = env.reset()
    assert info["instance_name"] == "tiny"
    assert observation["machine_loads"].shape == (3,)
    assert observation["valid_action_mask"].tolist() == [1, 1]


def test_reset_reports_the_instance_name_and_the_starting_shop():
    env = JobShopEnv(create_demo_instance())

    observation, info = env.reset(seed=0, options={})

    assert info["instance_name"] == "demo_3x2"
    assert info["makespan"] == 0
    assert {
        "current_time",
        "machine_loads",
        "job_progress",
        "remaining_work",
        "valid_action_mask",
    } <= set(observation)
    assert observation["current_time"].tolist() == [0]
    assert observation["remaining_work"].tolist() == pytest.approx([5, 6, 5])
    assert observation["valid_action_mask"].tolist() == [1, 1, 1]


def test_step_returns_a_gymnasium_result_and_accepts_a_numpy_action():
    env = JobShopEnv(create_demo_instance())
    observation, _ = env.reset()
    action = np.int64(np.flatnonzero(observation["valid_action_mask"])[0])

    result = env.step(action)

    assert len(result) == 5
    next_observation, reward, terminated, truncated, info = result
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    assert info["job_id"] == int(action)
    assert next_observation["current_time"][0] > observation["current_time"][0]
    assert next_observation["job_progress"][int(action)] == pytest.approx(0.5)


def test_environment_score_matches_the_simulator_for_the_same_schedule():
    instance = create_demo_instance()
    env = JobShopEnv(instance)
    simulator = JobShopSimulator(instance)
    env.reset()
    actions = [2, 0, 2]

    for action in actions:
        _, env_reward, env_done, truncated, env_info = env.step(action)
        _, simulator_reward, simulator_done, simulator_info = simulator.step(action)
        assert truncated is False
        assert env_reward == pytest.approx(simulator_reward)
        assert env_done is simulator_done
        assert env_info["total_reward"] == pytest.approx(simulator_info["total_reward"])
        assert env_info["finish_time"] == simulator_info["finish_time"]

    assert env.simulator.makespan == simulator.makespan


def test_on_time_completion_reward_comes_back_through_the_environment():
    env = JobShopEnv(
        JobShopInstance(
            name="on-time",
            num_machines=1,
            jobs=[
                Job(
                    job_id=0,
                    operations=[Operation(machine_id=0, processing_time=4, order=0)],
                    revenue=20,
                    deadline=4,
                    lateness_penalty=9,
                )
            ],
        )
    )
    env.reset()

    observation, reward, terminated, truncated, info = env.step(0)

    assert reward == pytest.approx(20)
    assert terminated is True
    assert truncated is False
    assert info["total_reward"] == pytest.approx(20)
    assert observation["valid_action_mask"].tolist() == [0]


def test_invalid_action_does_not_change_the_shop():
    env = JobShopEnv(create_demo_instance())
    env.reset()
    before = env.simulator.observation()

    with pytest.raises(ValueError, match="not valid"):
        env.step(3)

    after = env.simulator.observation()
    assert after["current_time"].tolist() == before["current_time"].tolist()
    np.testing.assert_array_equal(after["job_progress"], before["job_progress"])
    np.testing.assert_array_equal(after["remaining_work"], before["remaining_work"])
    np.testing.assert_array_equal(after["machine_loads"], before["machine_loads"])
    np.testing.assert_array_equal(after["valid_action_mask"], before["valid_action_mask"])


def test_episode_ends_after_every_operation_and_then_rejects_another_move():
    env = JobShopEnv(create_demo_instance())

    observation, rewards, terminated, truncated, info = _play_lowest_index(env)

    assert terminated is True
    assert truncated is False
    assert len(rewards) == 6
    assert observation["valid_action_mask"].tolist() == [0, 0, 0]
    assert info["total_reward"] == pytest.approx(129.91)
    finished_at = info["makespan"]
    with pytest.raises(ValueError, match="not valid"):
        env.step(0)
    assert env.simulator.makespan == finished_at


def test_reset_after_partial_progress_starts_over():
    env = JobShopEnv(create_demo_instance())
    env.reset()
    env.step(0)

    observation, info = env.reset()

    assert info["instance_name"] == "demo_3x2"
    assert info["makespan"] == 0
    assert observation["current_time"].tolist() == [0]
    assert observation["job_progress"].tolist() == [0, 0, 0]
    assert observation["valid_action_mask"].tolist() == [1, 1, 1]


def test_two_environments_do_not_share_progress():
    left = JobShopEnv(create_demo_instance())
    right = JobShopEnv(create_demo_instance())
    left.reset()
    right.reset()

    left.step(0)

    assert left.simulator.makespan == 3
    assert right.simulator.makespan == 0


def test_ansi_render_shows_the_scheduled_operation():
    env = JobShopEnv(create_demo_instance(), render_mode="ansi")
    env.reset()
    env.step(1)

    rendered = env.render()

    assert "M1: J1[0-4)" in rendered
    assert env.simulator.makespan == 4
