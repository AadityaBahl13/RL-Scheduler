import pytest

from conftest import assert_feasible_schedule
from rl_scheduler.baselines import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances
from rl_scheduler.envs.job_shop_env import JobShopEnv


@pytest.mark.parametrize("rule_name", sorted(DISPATCH_RULES))
def test_rules_produce_feasible_complete_schedules(rule_name):
    for benchmark in load_benchmark_instances():
        env = JobShopEnv(benchmark["instance"])
        metrics = run_episode(env, DISPATCH_RULES[rule_name], seed=0)

        assert env.simulator.done
        assert_feasible_schedule(env.simulator)
        assert metrics["makespan"] >= benchmark["instance"].makespan_lower_bound()


def test_random_rule_is_reproducible_with_seed():
    env = JobShopEnv(load_benchmark_instances()[0]["instance"])
    first = run_episode(env, DISPATCH_RULES["random"], seed=123)
    second = run_episode(env, DISPATCH_RULES["random"], seed=123)
    assert first == second


def test_spt_reaches_optimum_on_demo_with_insertion():
    env = JobShopEnv(load_benchmark_instances()[0]["instance"])
    assert run_episode(env, DISPATCH_RULES["spt"])["makespan"] == 11
