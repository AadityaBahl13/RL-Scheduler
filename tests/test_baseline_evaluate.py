"""Black-box tests for the dispatch-rule evaluation script."""

import pandas as pd
import pytest

from rl_scheduler.baselines.evaluate import evaluate

# Rounded means from five seeds. Deterministic rules do not use the seed.
# Random uses seeds 0 through 4. The two files are the same 3x3 shop with
# different synthetic revenues and deadlines, so rewards do not match.
FIVE_SEED_MEANS = {
    ("or_library_demo", "edd"): (20.0, 13.0, 89.229),
    ("or_library_demo", "fifo"): (14.0, 5.0, 105.312),
    ("or_library_demo", "mwkr"): (11.0, 3.0, 113.640),
    ("or_library_demo", "random"): (11.6, 2.6, 117.291),
    ("or_library_demo", "spt"): (11.0, 2.0, 118.550),
    ("taillard_demo", "edd"): (20.0, 14.0, 49.314),
    ("taillard_demo", "fifo"): (14.0, 6.0, 93.856),
    ("taillard_demo", "mwkr"): (11.0, 5.0, 99.669),
    ("taillard_demo", "random"): (11.6, 3.6, 106.920),
    ("taillard_demo", "spt"): (11.0, 3.0, 110.226),
}


def test_evaluate_rejects_fewer_than_one_seed(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        evaluate(seeds=0, output=str(tmp_path / "out.csv"))


def test_evaluate_writes_one_row_per_rule_and_seed(tmp_path):
    (tmp_path / "shop.txt").write_text("2 1\n3\n4\n")
    output = tmp_path / "nested" / "baseline_results.csv"

    results = evaluate(data_dir=str(tmp_path), seeds=2, output=str(output))
    saved = pd.read_csv(output)

    assert len(results) == 5 * 2
    assert set(results["rule"]) == {"random", "spt", "edd", "mwkr", "fifo"}
    assert sorted(results["seed"].unique()) == [0, 1]
    assert set(results["benchmark"]) == {"shop"}
    assert set(results["num_jobs"]) == {2}
    assert set(results["num_machines"]) == {1}
    assert {
        "benchmark",
        "rule",
        "seed",
        "num_jobs",
        "num_machines",
        "makespan",
        "total_tardiness",
        "total_reward",
    } <= set(results.columns)
    assert list(saved.columns) == list(results.columns)
    assert len(saved) == len(results)
    assert (results["makespan"] >= 7).all()


def test_unusable_directory_still_evaluates_the_demo(tmp_path):
    (tmp_path / "notes.txt").write_text("this is not a schedule\n")
    output = tmp_path / "out.csv"

    with pytest.warns(UserWarning, match="notes.txt"):
        results = evaluate(data_dir=str(tmp_path), seeds=1, output=str(output))

    assert set(results["benchmark"]) == {"demo_3x2"}
    assert set(results["num_jobs"]) == {3}
    assert set(results["num_machines"]) == {2}
    assert output.exists()


def test_five_seed_demo_means_match_the_recorded_table(tmp_path, demo_data_dir):
    results = evaluate(
        data_dir=str(demo_data_dir),
        seeds=5,
        output=str(tmp_path / "baseline_results.csv"),
    )
    means = (
        results.groupby(["benchmark", "rule"])[["makespan", "total_tardiness", "total_reward"]]
        .mean()
        .round(3)
    )

    assert len(results) == 2 * 5 * 5
    for key, expected in FIVE_SEED_MEANS.items():
        got = tuple(means.loc[key].tolist())
        assert got == pytest.approx(expected)

    deterministic = results[results["rule"] != "random"]
    assert (
        deterministic.groupby(["benchmark", "rule"])["makespan"].nunique() == 1
    ).all()
    assert results.loc[
        (results["benchmark"] == "or_library_demo") & (results["rule"] == "spt"),
        "total_reward",
    ].iloc[0] != pytest.approx(
        results.loc[
            (results["benchmark"] == "taillard_demo") & (results["rule"] == "spt"),
            "total_reward",
        ].iloc[0]
    )
