"""Black-box tests for the CP-SAT versus baseline comparison script."""

from pathlib import Path

import pandas as pd
import pytest

from rl_scheduler.solvers.evaluate import main

# The script rolls heuristics out with seed 42. Both demo files are the same
# 3x3 shop, so they share these makespans. Gap is percent over the CP-SAT value.
SEED_42_MAKESPANS = {
    "CP-SAT": 11,
    "RANDOM": 11,
    "SPT": 11,
    "EDD": 20,
    "MWKR": 11,
    "FIFO": 14,
}


def test_comparison_writes_makespan_gaps_for_both_demo_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    main()

    saved = pd.read_csv(Path("results") / "solver_comparison.csv")
    assert list(saved.columns) == [
        "benchmark",
        "method",
        "makespan",
        "optimal",
        "gap_percent",
    ]
    assert set(saved["benchmark"]) == {"or_library_demo", "taillard_demo"}
    assert set(saved["method"]) == set(SEED_42_MAKESPANS)
    assert len(saved) == 2 * len(SEED_42_MAKESPANS)

    for benchmark, group in saved.groupby("benchmark"):
        makespans = dict(zip(group["method"], group["makespan"]))
        assert makespans == SEED_42_MAKESPANS
        for _, row in group.iterrows():
            if row["method"] == "CP-SAT":
                assert bool(row["optimal"]) is True
                assert row["gap_percent"] == pytest.approx(0)
            else:
                assert bool(row["optimal"]) is False
                expected_gap = round(100 * (row["makespan"] - 11) / 11, 2)
                assert row["gap_percent"] == pytest.approx(expected_gap)
        assert benchmark in {"or_library_demo", "taillard_demo"}
