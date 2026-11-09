"""Train via the real CLI and verify saved artifacts through public APIs."""

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rl_scheduler.agents.experiments import load_policy
from rl_scheduler.agents.reinforce import evaluate
from rl_scheduler.data.generator import generate_instances

MODULE = "rl_scheduler.agents.reinforce"


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_training_cli_artifacts_reproduce_evaluation(mode, run_module, tmp_path):
    out = tmp_path / mode
    result = run_module(MODULE, "--updates", 3, "--batch-size", 2,
        "--jobs", 2, "--machines", 2, "--seed", 7, "--data-seed", 50,
        "--validation-seed", 100, "--validation-count", 2, "--eval-every", 2,
        "--reward-mode", mode, "--out", out)
    assert result.returncode == 0, result.stderr
    scores = json.loads(result.stdout)
    config = json.loads((out / "config.json").read_text())
    assert config["data_seed"] == 50 and config["seed"] == 7
    assert config["reward_mode"] == mode
    with (out / "training.csv").open() as handle:
        training = list(csv.DictReader(handle))
    assert [int(row["update"]) for row in training] == [1, 2, 3]
    assert np.isfinite([[float(v) for v in row.values()] for row in training]).all()
    with (out / "validation_curve.csv").open() as handle:
        curve = list(csv.DictReader(handle))
    assert [int(r["update"]) for r in curve] == [0, 2, 3]  # Include non-divisible final update.
    best, checkpoint = load_policy(out / "best_policy.pt")
    expected_best = max(curve, key=lambda r: float(r["net_revenue"]))
    assert checkpoint["update"] == int(expected_best["update"])
    instances = generate_instances(2, 2, 2, seed=100)
    best_rows = evaluate(best, instances, include_baselines=False)
    assert np.mean([r["net_revenue"] for r in best_rows]) == pytest.approx(float(expected_best["net_revenue"]))
    final, _ = load_policy(out / "policy.pt")
    actual = evaluate(final, instances, random_seed=7)
    with (out / "validation.csv").open() as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == len(actual) == 12
    for recorded, measured in zip(saved, actual):
        assert recorded["instance"] == measured["instance"]
        assert recorded["method"] == measured["method"]
        for metric in ("makespan", "net_revenue", "weighted_tardiness"):
            assert float(recorded[metric]) == pytest.approx(measured[metric])
    for method, score in scores.items():
        assert score == pytest.approx(np.mean([r["net_revenue"] for r in actual if r["method"] == method]))


def test_cli_rejects_overlap_before_creating_artifacts(run_module, tmp_path):
    out = tmp_path / "bad"
    result = run_module(MODULE, "--updates", 2, "--batch-size", 2,
                        "--data-seed", 100, "--validation-seed", 103, "--out", out)
    assert result.returncode != 0
    assert "overlap" in result.stderr
    assert not out.exists()
