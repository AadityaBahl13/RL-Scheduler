"""Public policy behavior independent of hidden-layer structure or learned weights."""

from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rl_scheduler.agents.reinforce import DispatchPolicy, evaluate, rollout
from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.simulator.job_shop import Job, JobShopInstance, Operation


def test_evaluation_is_repeatable_and_does_not_mutate_policy_or_data():
    instances = [generate_instance(2, 3, 31), generate_instance(4, 2, 32)]
    originals = deepcopy(instances)
    policy = DispatchPolicy()
    weights = {name: value.clone() for name, value in policy.state_dict().items()}
    first = evaluate(policy, instances, random_seed=8)
    assert first == evaluate(policy, instances, random_seed=8)
    assert instances == originals
    assert all(torch.equal(weights[k], v) for k, v in policy.state_dict().items())
    assert all(p.grad is None for p in policy.parameters())
    assert len(first) == 2 * (1 + len(DISPATCH_RULES))
    assert {r["method"] for r in first} == {"reinforce", *DISPATCH_RULES}
    only_policy = evaluate(policy, instances, include_baselines=False)
    assert only_policy == [r for r in first if r["method"] == "reinforce"]
    for row in first:
        instance = next(i for i in instances if i.name == row["instance"])
        assert row["net_revenue"] + row["weighted_tardiness"] == pytest.approx(
            sum(j.revenue for j in instance.jobs))
        assert row["makespan"] >= instance.makespan_lower_bound()
    assert evaluate(policy, []) == []


def test_job_relabeling_relabels_probabilities():
    original = generate_instance(4, 3, 77)
    order = [2, 0, 3, 1]
    reordered = deepcopy(original)
    reordered.jobs = [deepcopy(original.jobs[i]) for i in order]
    for index, job in enumerate(reordered.jobs):
        job.job_id = index
    policy = DispatchPolicy()
    with torch.no_grad():
        left = policy.distribution(JobShopEnv(original)).probs.numpy()
        right = policy.distribution(JobShopEnv(reordered)).probs.numpy()
    np.testing.assert_allclose(right, left[order], rtol=1e-6)


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_one_job_has_probability_one_zero_entropy_and_finite_gradient(mode):
    instance = JobShopInstance("single", [Job(0, [Operation(0, 0, 0), Operation(0, 0, 1)])], 1)
    env = JobShopEnv(instance, reward_mode=mode)
    policy = DispatchPolicy()
    assert policy.distribution(env).probs.tolist() == [1.0]
    logs, entropies, rewards = rollout(policy, env)
    assert logs.tolist() == [0, 0]
    assert entropies.tolist() == [0, 0]
    assert rewards == [0, 0]
    (logs.sum() + entropies.sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters())
