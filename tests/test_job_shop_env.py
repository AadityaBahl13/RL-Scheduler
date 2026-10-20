import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_scheduler.data.benchmark_loader import create_demo_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv


def test_passes_gymnasium_env_checker():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # unbounded Box warnings are expected
        check_env(JobShopEnv(create_demo_instance()), skip_render_check=True)


def test_observations_stay_inside_observation_space():
    env = JobShopEnv(create_demo_instance())
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)

    terminated = False
    while not terminated:
        action = int(np.flatnonzero(observation["valid_action_mask"])[0])
        observation, _, terminated, _, _ = env.step(action)
        assert env.observation_space.contains(observation)


def test_reset_returns_valid_action_mask():
    env = JobShopEnv(create_demo_instance())
    observation, info = env.reset()

    assert observation["valid_action_mask"].tolist() == [1, 1, 1]
    assert observation["current_time"].tolist() == [0.0]
    assert info["action_mask"].tolist() == [1, 1, 1]
    assert env.action_masks().dtype == bool


def test_step_advances_state_and_reward():
    env = JobShopEnv(create_demo_instance())
    observation, _ = env.reset()

    next_observation, reward, terminated, truncated, info = env.step(0)

    assert next_observation["current_time"][0] > observation["current_time"][0]
    assert next_observation["job_progress"][0] == pytest.approx(0.5)
    assert next_observation["next_machine"][0] == 1
    assert info["job_id"] == 0
    assert reward < 0  # intermediate step penalty
    assert not terminated
    assert not truncated


def test_environment_completes_after_all_jobs_are_scheduled():
    env = JobShopEnv(create_demo_instance())
    observation, _ = env.reset()
    steps = 0
    terminated = False
    while not terminated:
        action = int(np.flatnonzero(observation["valid_action_mask"])[0])
        observation, _, terminated, _, info = env.step(action)
        steps += 1

    assert steps == sum(len(job.operations) for job in env.instance.jobs)
    assert not observation["valid_action_mask"].any()
    assert (observation["next_machine"] == -1).all()
    assert info["makespan"] > 0


def test_invalid_action_raises():
    env = JobShopEnv(create_demo_instance())
    env.reset()
    env.step(0)
    env.step(0)
    with pytest.raises(ValueError):
        env.step(0)


def test_ansi_render_shows_each_machine():
    env = JobShopEnv(create_demo_instance(), render_mode="ansi")
    env.reset()
    env.step(0)
    text = env.render()
    assert "M0: J0[0-3)" in text
    assert "M1:" in text
