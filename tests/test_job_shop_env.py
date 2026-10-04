import numpy as np

from rl_scheduler.data.benchmark_loader import create_demo_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv


def test_reset_returns_valid_action_mask():
    env = JobShopEnv(create_demo_instance())
    observation, _ = env.reset()

    assert observation["valid_action_mask"].sum() > 0
    assert observation["valid_action_mask"].shape == (len(env.instance.jobs),)
    assert observation["current_time"] == 0.0


def test_step_advances_state_and_reward():
    env = JobShopEnv(create_demo_instance())
    observation, _ = env.reset()

    action = int(np.argmax(observation["valid_action_mask"]))
    next_observation, reward, terminated, truncated, info = env.step(action)

    assert next_observation["current_time"] > observation["current_time"]
    assert info["job_id"] == action
    assert reward >= -1e9
    assert not terminated
    assert not truncated


def test_environment_completes_after_all_jobs_are_scheduled():
    env = JobShopEnv(create_demo_instance())
    observation, _ = env.reset()

    for _ in range(100):
        mask = observation["valid_action_mask"]
        if not mask.any():
            break
        action = int(np.argmax(mask))
        observation, _, terminated, _, _ = env.step(action)
        if terminated:
            break

    assert terminated is True
