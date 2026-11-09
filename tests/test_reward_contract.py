"""Reward contracts checked through reset/step, without simulator internals."""

from itertools import permutations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation


def tiny_shop():
    return JobShopInstance("two_jobs", [
        Job(0, [Operation(0, 2, 0), Operation(1, 1, 1)],
            revenue=10, deadline=2, lateness_penalty=3),
        Job(1, [Operation(1, 1, 0), Operation(0, 2, 1)],
            revenue=20, deadline=3, lateness_penalty=5),
    ], 2)


@pytest.mark.parametrize("insertion", [True, False])
@pytest.mark.parametrize("actions", sorted(set(permutations([0, 0, 1, 1]))))
def test_every_small_dispatch_order_has_correct_rewards(actions, insertion):
    instance = tiny_shop()
    totals = []
    schedules = []
    for mode in ("dense", "sparse"):
        env = JobShopEnv(instance, reward_mode=mode, insertion=insertion, step_penalty=999)
        obs, info = env.reset(seed=17)
        assert info["net_revenue"] == info["total_weighted_tardiness"] == 0
        rewards, schedule = [], []
        completion, progress = {}, [0, 0]
        previous_end = [job.release_time for job in instance.jobs]
        for step, action in enumerate(actions):
            assert obs["valid_action_mask"][action] == 1
            obs, reward, done, truncated, info = env.step(action)
            operation = instance.jobs[action].operations[progress[action]]
            assert info["finish_time"] - info["start_time"] == operation.processing_time
            assert info["start_time"] >= previous_end[action]
            previous_end[action] = info["finish_time"]
            progress[action] += 1
            if progress[action] == 2:
                completion[action] = info["finish_time"]
            weighted = sum(max(0, finish - instance.jobs[j].deadline)
                           * instance.jobs[j].lateness_penalty for j, finish in completion.items())
            earned = sum(instance.jobs[j].revenue for j in completion) - weighted
            assert info["total_weighted_tardiness"] == pytest.approx(weighted)
            assert info["net_revenue"] == pytest.approx(earned)
            assert done == (step == 3)
            assert not truncated
            assert env.observation_space.contains(obs)
            if mode == "sparse" and not done:
                assert reward == 0
            rewards.append(reward)
            schedule.append((info["machine_id"], info["start_time"], info["finish_time"]))
        for machine in range(2):
            intervals = sorted((s, e) for m, s, e in schedule if m == machine)
            assert all(end <= start for (_, end), (start, _) in zip(intervals, intervals[1:]))
        assert sum(rewards) == pytest.approx(earned)
        assert info["total_reward"] == pytest.approx(earned)
        assert not obs["valid_action_mask"].any()
        with pytest.raises(ValueError):
            env.step(0)
        totals.append(sum(rewards))
        schedules.append(schedule)
    assert totals[0] == pytest.approx(totals[1])
    assert schedules[0] == schedules[1]


@pytest.mark.parametrize("mode", ["legacy", "dense", "sparse"])
def test_reward_modes_satisfy_gymnasium_contract(mode):
    check_env(JobShopEnv(tiny_shop(), reward_mode=mode), skip_render_check=True)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_zero_duration_single_job_and_initial_lateness(mode):
    instance = JobShopInstance("zero", [Job(0, [Operation(0, 0, 0)],
        revenue=2, deadline=1, lateness_penalty=3, release_time=4)], 1)
    env = JobShopEnv(instance, reward_mode=mode)
    env.reset()
    obs, reward, done, _, info = env.step(0)
    assert reward == -7  # 2 - (4 - 1) * 3
    assert done and info["net_revenue"] == -7
    assert env.observation_space.contains(obs)
    obs, info = env.reset()
    assert info["net_revenue"] == info["total_weighted_tardiness"] == 0
    np.testing.assert_array_equal(obs["valid_action_mask"], [1])
