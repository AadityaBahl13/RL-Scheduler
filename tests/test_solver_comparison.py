"""Black-box tests for the CP-SAT versus baseline comparison script."""

import pandas as pd
import pytest

from conftest import BENCHMARK_DIR
from rl_scheduler.solvers.evaluate import evaluate

# Mean makespan over five seeds on the 3x3 demo shop (CP-SAT optimum 11).
# Deterministic rules ignore the seed; Random uses seeds 0..4.
FIVE_SEED_MEAN_MAKESPANS = {
    "CP-SAT": 11.0,
    "CP-SAT-WT": None,  # revenue-optimal schedule; its makespan is not pinned
    "RANDOM": 11.6,
    "SPT": 11.0,
    "EDD": 20.0,
    "MWKR": 11.0,
    "FIFO": 14.0,
}


def test_evaluate_rejects_fewer_than_one_seed(tmp_path, demo_data_dir):
    with pytest.raises(ValueError, match="at least 1"):
        evaluate(data_dir=str(demo_data_dir), seeds=0, output=str(tmp_path / "out.csv"))


def test_comparison_writes_mean_gaps_for_both_demo_files(tmp_path, demo_data_dir):
    output = tmp_path / "results" / "solver_comparison.csv"

    summary = evaluate(data_dir=str(demo_data_dir), seeds=5, output=str(output))
    saved = pd.read_csv(output)

    assert len(saved) == len(summary) == 2 * len(FIVE_SEED_MEAN_MAKESPANS)
    assert set(saved["benchmark"]) == {"or_library_demo", "taillard_demo"}
    assert set(saved["method"]) == set(FIVE_SEED_MEAN_MAKESPANS)
    assert saved["solver_proved_optimal"].all()

    for _, group in saved.groupby("benchmark"):
        means = dict(zip(group["method"], group["mean_makespan"]))
        for method, expected in FIVE_SEED_MEAN_MAKESPANS.items():
            if expected is not None:
                assert means[method] == pytest.approx(expected)
        assert means["CP-SAT-WT"] >= 11
        for _, row in group.iterrows():
            expected_gap = round(100 * (row["mean_makespan"] - 11) / 11, 2)
            assert row["mean_gap_percent"] == pytest.approx(expected_gap)


def test_rule_rows_report_seed_count_and_match_rate(tmp_path, demo_data_dir):
    summary = evaluate(
        data_dir=str(demo_data_dir), seeds=3, output=str(tmp_path / "out.csv")
    )
    rules = summary[~summary["method"].str.startswith("CP-SAT")]

    assert (rules["seeds_evaluated"] == 3).all()
    by_method = rules[rules["benchmark"] == "or_library_demo"].set_index("method")
    assert by_method.loc["MWKR", "matched_optimum"] == pytest.approx(1.0)
    assert by_method.loc["SPT", "matched_optimum"] == pytest.approx(1.0)
    assert by_method.loc["EDD", "matched_optimum"] == pytest.approx(0.0)
    assert 0.0 <= by_method.loc["RANDOM", "matched_optimum"] <= 1.0


def test_revenue_gaps_are_relative_to_the_weighted_tardiness_optimum(tmp_path, demo_data_dir):
    summary = evaluate(data_dir=str(demo_data_dir), seeds=2, output=str(tmp_path / "out.csv"))

    assert summary["revenue_proved_optimal"].all()
    for _, group in summary.groupby("benchmark"):
        by_method = group.set_index("method")
        best = by_method.loc["CP-SAT-WT", "mean_net_revenue"]
        assert by_method.loc["CP-SAT-WT", "revenue_gap_percent"] == pytest.approx(0)
        # No method earns more than the revenue optimum.
        assert (group["mean_net_revenue"] <= best + 1e-6).all()
        assert (group["revenue_gap_percent"] >= -1e-6).all()


def test_best_known_makespan_is_attached_for_published_instances(tmp_path):
    data_dir = tmp_path / "ft"
    data_dir.mkdir()
    (data_dir / "ft06.txt").write_text((BENCHMARK_DIR / "ft06.txt").read_text())

    summary = evaluate(data_dir=str(data_dir), seeds=1, output=str(tmp_path / "out.csv"))

    assert (summary["best_known_makespan"] == 55).all()
    assert summary.set_index("method").loc["CP-SAT", "mean_makespan"] == 55
