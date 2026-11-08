"""Black-box tests for which job each dispatch rule picks."""

import numpy as np

from rl_scheduler.baselines.dispatch_rules import (
    edd_rule,
    fifo_rule,
    mwkr_rule,
    random_rule,
    run_episode,
    spt_rule,
)
from rl_scheduler.data.benchmark_loader import create_demo_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, JobShopSimulator, Operation

RNG = np.random.default_rng(0)


def _shop(jobs, machines):
    return JobShopInstance(name="rules", jobs=jobs, num_machines=machines)


def test_spt_picks_the_shorter_next_operation_and_breaks_ties_by_job_id():
    shorter = _shop(
        [
            Job(0, [Operation(0, 5, 0)]),
            Job(1, [Operation(0, 2, 0)]),
        ],
        machines=1,
    )
    tied = _shop(
        [
            Job(0, [Operation(0, 4, 0)]),
            Job(1, [Operation(0, 4, 0)]),
        ],
        machines=1,
    )

    assert spt_rule(JobShopSimulator(shorter), RNG) == 1
    assert spt_rule(JobShopSimulator(tied), RNG) == 0


def test_edd_picks_the_earlier_deadline():
    instance = _shop(
        [
            Job(0, [Operation(0, 1, 0)], deadline=100),
            Job(1, [Operation(0, 5, 0)], deadline=1),
        ],
        machines=1,
    )

    assert edd_rule(JobShopSimulator(instance), RNG) == 1
    assert spt_rule(JobShopSimulator(instance), RNG) == 0


def test_mwkr_picks_the_job_with_the_most_work_left():
    instance = _shop(
        [
            Job(0, [Operation(0, 1, 0)]),
            Job(1, [Operation(0, 3, 0), Operation(1, 3, 1)]),
        ],
        machines=2,
    )

    assert mwkr_rule(JobShopSimulator(instance), RNG) == 1
    assert spt_rule(JobShopSimulator(instance), RNG) == 0


def test_fifo_picks_the_job_that_can_start_sooner():
    instance = _shop(
        [
            Job(0, [Operation(0, 3, 0)], release_time=5),
            Job(1, [Operation(0, 3, 0)], release_time=0),
        ],
        machines=1,
    )

    assert fifo_rule(JobShopSimulator(instance), RNG) == 1
    assert spt_rule(JobShopSimulator(instance), RNG) == 0


def test_rules_skip_a_job_that_is_already_finished():
    instance = _shop(
        [
            Job(0, [Operation(0, 4, 0)]),
            Job(1, [Operation(0, 1, 0)]),
        ],
        machines=1,
    )
    simulator = JobShopSimulator(instance)
    simulator.step(1)

    assert spt_rule(simulator, RNG) == 0
    assert edd_rule(simulator, RNG) == 0
    assert random_rule(simulator, RNG) == 0


def test_run_episode_returns_the_finished_shops_metrics():
    env = JobShopEnv(create_demo_instance())

    metrics = run_episode(env, spt_rule, seed=0)

    assert env.simulator.done
    assert metrics == {
        "makespan": env.simulator.makespan,
        "total_tardiness": env.simulator.total_tardiness,
        "total_reward": env.simulator.total_reward,
    }
