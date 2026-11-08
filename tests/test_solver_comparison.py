"""Black-box tests for the CP-SAT versus baseline comparison script."""

import pandas as pd
import pytest

from rl_scheduler.solvers.evaluate import evaluate

# Mean makespan over five seeds on the 3x3 demo shop (CP-SAT optimum 11).
# Deterministic rules ignore the seed; Random uses seeds 0..4.
FIVE_SEED_MEAN_MAKESPANS = {
    "CP-SAT": 11.0,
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
        assert means == pytest.approx(FIVE_SEED_MEAN_MAKESPANS)
        for _, row in group.iterrows():
            expected_gap = round(100 * (row["mean_makespan"] - 11) / 11, 2)
            assert row["mean_gap_percent"] == pytest.approx(expected_gap)


def test_rule_rows_report_seed_count_and_match_rate(tmp_path, demo_data_dir):
    summary = evaluate(
        data_dir=str(demo_data_dir), seeds=3, output=str(tmp_path / "out.csv")
    )
    rules = summary[summary["method"] != "CP-SAT"]

    assert (rules["seeds_evaluated"] == 3).all()
    by_method = rules[rules["benchmark"] == "or_library_demo"].set_index("method")
    assert by_method.loc["MWKR", "matched_optimum"] == pytest.approx(1.0)
    assert by_method.loc["SPT", "matched_optimum"] == pytest.approx(1.0)
    assert by_method.loc["EDD", "matched_optimum"] == pytest.approx(0.0)
    assert 0.0 <= by_method.loc["RANDOM", "matched_optimum"] <= 1.0
