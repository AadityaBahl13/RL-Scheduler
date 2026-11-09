"""Malformed input and serialization boundaries not covered by happy-path fixtures."""

import pytest

from rl_scheduler.data.benchmark_loader import parse_job_shop_text
from rl_scheduler.data.generator import format_or_library
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation


@pytest.mark.parametrize("text", [
    "Times\n1 2\nMachines\n1 2\n",  # No Taillard dimensions.
    "2 2\nTimes\n1 2\nMachines\n1 2\n2 1\n",  # Missing processing-time row.
    "1 2\n0 0 3\n1 1 2\n",  # Triplet refers to a nonexistent job.
])
def test_malformed_benchmarks_raise_clear_errors(text):
    with pytest.raises(ValueError):
        parse_job_shop_text(text)


def test_valid_ragged_shop_cannot_be_silently_serialized_as_rectangular():
    shop = JobShopInstance("ragged", [
        Job(0, [Operation(0, 1, 0)]),
        Job(1, [Operation(1, 1, 0), Operation(0, 1, 1)]),
    ], 2)
    with pytest.raises(ValueError, match="same number of operations"):
        format_or_library(shop)
    env = JobShopEnv(shop)
    env.reset()
    for action in (0, 1, 1):
        _, _, done, _, _ = env.step(action)
    assert done
    assert env.simulator.earliest_start(0) is None
    assert env.simulator.earliest_start(1) is None


def test_no_machines_is_invalid():
    with pytest.raises(ValueError, match="num_machines"):
        JobShopInstance("no_machines", [Job(0, [Operation(0, 1, 0)])], 0)


def test_render_mode_contract():
    with pytest.raises(ValueError, match="render_mode"):
        JobShopEnv(render_mode="rgb_array")
    assert JobShopEnv().render() is None
