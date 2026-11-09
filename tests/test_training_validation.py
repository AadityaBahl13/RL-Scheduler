"""Input-validation and split-boundary regression tests for the trainer."""

import pytest

pytest.importorskip("torch")
from rl_scheduler.agents.reinforce import train


@pytest.mark.parametrize("override", [
    {"updates": 0}, {"batch_size": 1}, {"jobs": 0}, {"machines": 0},
    {"validation_count": 0}, {"seed": -1}, {"data_seed": -1},
    {"validation_seed": -1}, {"eval_every": 0}, {"reward_mode": "legacy"},
    {"learning_rate": 0}, {"learning_rate": float("nan")},
    {"learning_rate": float("inf")}, {"entropy_coef": -1},
    {"entropy_coef": float("nan")}, {"entropy_coef": float("inf")},
])
def test_invalid_training_parameters_fail_before_writing(override, tmp_path):
    out = tmp_path / "invalid"
    arguments = dict(updates=1, batch_size=2, jobs=2, machines=2, validation_count=1)
    with pytest.raises(ValueError):
        train(**{**arguments, **override}, out=out)
    assert not out.exists()


@pytest.mark.parametrize("data_seed,validation_seed", [(0, 2), (2, 0)])
def test_adjacent_data_ranges_are_allowed(data_seed, validation_seed, tmp_path):
    train(updates=1, batch_size=2, jobs=1, machines=1, validation_count=2,
          data_seed=data_seed, validation_seed=validation_seed, out=tmp_path)
    assert (tmp_path / "policy.pt").exists()


@pytest.mark.parametrize("data_seed,validation_seed", [(0, 1), (1, 0)])
def test_overlapping_data_ranges_are_rejected_in_both_directions(data_seed, validation_seed, tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        train(updates=1, batch_size=2, validation_count=2, data_seed=data_seed,
              validation_seed=validation_seed, out=tmp_path / "invalid")
