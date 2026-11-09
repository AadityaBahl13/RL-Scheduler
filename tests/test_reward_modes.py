"""Reward invariants, independent of the optional torch dependency."""

import pytest

from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation
from conftest import assert_feasible_schedule


@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("insertion", [True, False])
def test_return_equals_net_revenue(mode, insertion):
    instance = generate_instance(3, 3, seed=7)
    # Also exercise an initially positive lower bound and release times.
    instance.jobs[0].release_time = 50
    instance.jobs[0].deadline = 0
    env = JobShopEnv(instance, reward_mode=mode, insertion=insertion)
    env.reset()
    initial_bound = env.simulator.weighted_tardiness_lower_bound()
    assert initial_bound > 0
    rewards = []
    while not env.simulator.done:
        previous = env.simulator.weighted_tardiness_lower_bound()
        _, reward, done, _, info = env.step(env.simulator.available_actions()[-1])
        assert env.simulator.weighted_tardiness_lower_bound() >= previous - 1e-8
        if mode == "sparse" and not done:
            assert reward == 0
        rewards.append(reward)
    assert sum(rewards) == pytest.approx(info["net_revenue"])
    assert sum(rewards) == pytest.approx(env.simulator.total_reward)
    assert env.simulator.weighted_tardiness_lower_bound() == pytest.approx(info["total_weighted_tardiness"])
    assert_feasible_schedule(env.simulator)
    env.reset()
    assert env.simulator.total_reward == 0
    assert env.simulator.weighted_tardiness_lower_bound() == initial_bound


def test_dense_reward_distinguishes_decisions():
    instance = JobShopInstance("contention", [
        Job(0, [Operation(0, 5, 0)], deadline=5, lateness_penalty=1),
        Job(1, [Operation(0, 1, 0), Operation(1, 1, 1)], deadline=2, lateness_penalty=4),
    ], 2)
    env = JobShopEnv(instance, reward_mode="dense")
    env.step(0)
    assert env.step(1)[1] == -20
    env.reset()
    assert env.step(1)[1] == 0


def test_bad_reward_mode():
    with pytest.raises(ValueError, match="reward_mode"):
        JobShopEnv(reward_mode="unknown")
