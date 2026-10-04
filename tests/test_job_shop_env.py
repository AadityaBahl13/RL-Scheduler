import numpy as np

from rl_scheduler.data.benchmark_loader import (
    create_demo_instance,
    inject_synthetic_job_values,
    parse_job_shop_text,
)
from rl_scheduler.envs.job_shop_env import JobShopEnv


def test_parse_job_shop_text_creates_instance():
    text = """2 2
0 3
1 2
1 4
0 2
"""

    instance = parse_job_shop_text(text, "toy")

    assert instance.name == "toy"
    assert instance.num_machines == 2
    assert len(instance.jobs) == 2
    assert instance.jobs[0].operations[0].machine_id == 0
    assert instance.jobs[1].operations[1].processing_time == 2


def test_inject_synthetic_job_values_sets_deadlines_and_penalty():
    instance = create_demo_instance()
    instance = inject_synthetic_job_values(instance, seed=7)

    assert all(job.revenue > 0 for job in instance.jobs)
    assert all(job.deadline > 0 for job in instance.jobs)
    assert all(job.lateness_penalty > 0 for job in instance.jobs)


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
