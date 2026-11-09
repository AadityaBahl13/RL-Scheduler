"""Tests for masked REINFORCE training and checkpoint reproducibility."""

import csv
import pytest

torch = pytest.importorskip("torch")
from rl_scheduler.agents.reinforce import DispatchPolicy, features, returns_to_go, rollout, train
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv
from conftest import assert_feasible_schedule


def test_mask_and_completed_episode():
    env = JobShopEnv(generate_instance(3, 3, 5), reward_mode="dense")
    policy = DispatchPolicy()
    for _ in range(3):
        env.step(0)
    distribution = policy.distribution(env)
    assert distribution.probs[0].item() == 0
    assert torch.isfinite(features(env)).all()
    while not env.simulator.done:
        env.step(policy.distribution(env).sample().item())
    assert_feasible_schedule(env.simulator)
    with pytest.raises(ValueError, match="completed"):
        policy.distribution(env)


def test_returns_and_gradient():
    assert returns_to_go([1, -2, 4]).tolist() == [3, 2, 4]
    torch.manual_seed(1)
    policy = DispatchPolicy()
    env = JobShopEnv(generate_instance(3, 3, 2), reward_mode="dense")
    logs, _, rewards = rollout(policy, env)
    (-(logs * returns_to_go(rewards)).sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters())
    assert any(p.grad.abs().sum() > 0 for p in policy.parameters())
    assert_feasible_schedule(env.simulator)


def test_training_reproducibility_and_checkpoint(tmp_path):
    torch.manual_seed(4)
    initial = DispatchPolicy().state_dict()
    kwargs = dict(updates=2, batch_size=2, seed=4, validation_count=2)
    first = train(**kwargs, out=tmp_path / "a")
    second = train(**kwargs, out=tmp_path / "b")
    assert first == second
    saved = torch.load(tmp_path / "a/policy.pt", weights_only=True)
    assert any(not torch.equal(initial[k], saved["state_dict"][k]) for k in initial)
    policy = DispatchPolicy(saved["hidden_size"])
    policy.load_state_dict(saved["state_dict"])
    with (tmp_path / "a/validation.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 12
    assert (tmp_path / "a/training.csv").read_text() == (tmp_path / "b/training.csv").read_text()


def test_overlapping_splits_rejected(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        train(updates=2, batch_size=2, seed=0, validation_seed=3, out=tmp_path)
