"""Check cohort matching and the revenue normalization used in the figures."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
spec = importlib.util.spec_from_file_location(
    "plot_results", Path(__file__).resolve().parents[1] / "scripts" / "plot_results.py"
)
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)


def test_method_comparison_matches_instances_and_averages_seeds():
    rows = [dict(suite="test", training_size=3, method=method, seed=seed,
                 instance=instance, net_revenue=value + 10 * seed)
            for method in plots.LABELS for seed in (0, 1)
            for instance, value in (("a", 10), ("b", 30))]
    frame = pd.DataFrame(rows)
    scores = plots.common_method_scores(frame, "test", 3)
    np.testing.assert_allclose(scores['mean'], 25)
    np.testing.assert_allclose(scores['std'], np.sqrt(50))
    with pytest.raises(ValueError, match="Different test instances"):
        plots.common_method_scores(frame.iloc[1:], "test", 3)
    with pytest.raises(ValueError, match="Duplicate results"):
        plots.common_method_scores(pd.concat([frame, frame.iloc[:1]]), "test", 3)


def test_advantage_handles_negative_revenue_and_averages_random():
    frame = pd.DataFrame([
        dict(suite="test", instance="a", method=method, net_revenue=revenue, gross_revenue=100)
        for method, revenue in [("random", 20), ("random", -100), ("spt", -30),
                                ("reinforce_dense", -20), ("reinforce_sparse", -50)]
    ])
    scores = plots.heuristic_advantage(frame)
    np.testing.assert_allclose(scores.advantage, [10, -20])
    with pytest.raises(ValueError, match="heuristic references"):
        plots.heuristic_advantage(frame[frame.method.str.startswith("reinforce")])


def test_figures_reject_partial_training_runs(tmp_path):
    pd.DataFrame([dict(training_size=3, reward_mode="dense", seed=0, update=200)]).to_csv(
        tmp_path / "training_progress.csv", index=False)
    pd.DataFrame([dict(method="random")]).to_csv(tmp_path / "generalization_results.csv", index=False)
    (tmp_path / "learning_suite").mkdir()
    pd.DataFrame([dict(method="random")]).to_csv(
        tmp_path / "learning_suite" / "learning_results.csv", index=False)
    with pytest.raises(ValueError, match="completed default study"):
        plots.plot_results(tmp_path)
    assert not list(tmp_path.glob('*.png'))
