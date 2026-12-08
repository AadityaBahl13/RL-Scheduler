"""Classic priority dispatching rules, used as non-learned baselines.

Each rule is a function ``(simulator, rng) -> job_id`` that picks among the
simulator's currently valid actions. Ties break on the lowest job id.
"""

from __future__ import annotations

from functools import partial
from typing import Callable, Dict, Optional

import numpy as np

from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import JobShopSimulator

DispatchRule = Callable[[JobShopSimulator, np.random.Generator], int]


def _argmin(simulator: JobShopSimulator, key) -> int:
    return min(simulator.available_actions(), key=lambda job_id: (key(job_id), job_id))


def random_rule(simulator: JobShopSimulator, rng: np.random.Generator) -> int:
    return int(rng.choice(simulator.available_actions()))


def spt_rule(simulator: JobShopSimulator, rng: np.random.Generator) -> int:
    """Shortest Processing Time of the job's next operation."""
    return _argmin(simulator, lambda j: simulator.next_operation(j).processing_time)


def edd_rule(simulator: JobShopSimulator, rng: np.random.Generator) -> int:
    """Earliest Due Date."""
    return _argmin(simulator, lambda j: simulator.instance.jobs[j].deadline)


def mwkr_rule(simulator: JobShopSimulator, rng: np.random.Generator) -> int:
    """Most WorK Remaining."""
    return _argmin(simulator, lambda j: -simulator.remaining_work(j))


def fifo_rule(simulator: JobShopSimulator, rng: np.random.Generator) -> int:
    """Earliest possible start time of the next operation (first come, first served)."""
    return _argmin(simulator, simulator.earliest_start)


def delay_rule(simulator: JobShopSimulator, rng: np.random.Generator, *, weighted: bool) -> int:
    """Prioritize the job whose projected tardiness rises most under a common delay."""
    actions = simulator.available_actions()
    delay = np.mean([simulator.next_operation(j).processing_time for j in actions])

    def priority(j):
        job = simulator.instance.jobs[j]
        slack = job.deadline - simulator.earliest_start(j) - simulator.remaining_work(j)
        increase = max(0, delay - slack) - max(0, -slack)
        weight = job.lateness_penalty if weighted else 1.0
        return (-weight * increase, simulator.next_operation(j).processing_time, j)

    return min(actions, key=priority)


DELAY_RULES = {
    "delay": partial(delay_rule, weighted=False),
    "weighted_delay": partial(delay_rule, weighted=True),
}


DISPATCH_RULES: Dict[str, DispatchRule] = {
    "random": random_rule,
    "spt": spt_rule,
    "edd": edd_rule,
    "mwkr": mwkr_rule,
    "fifo": fifo_rule,
}


def run_episode(
    env: JobShopEnv, rule: DispatchRule, seed: Optional[int] = None
) -> Dict[str, float]:
    """Roll out one full episode with ``rule`` and return summary metrics."""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    terminated = False
    while not terminated:
        _, _, terminated, _, _ = env.step(rule(env.simulator, rng))
    simulator = env.simulator
    return {
        "makespan": simulator.makespan,
        "total_tardiness": simulator.total_tardiness,
        "total_reward": simulator.total_reward,
    }
