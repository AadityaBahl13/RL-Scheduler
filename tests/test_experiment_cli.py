"""Complete study CLI with real benchmark files and tiny training budgets."""

import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from conftest import BENCHMARK_DIR

MODULE = "rl_scheduler.agents.experiments"


def test_study_cli_covers_all_suites_and_preserves_existing_results(run_module, tmp_path):
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    for name in ("or_library_demo", "taillard_demo", "ft06", "la01"):
        shutil.copy(BENCHMARK_DIR / f"{name}.txt", benchmarks)
    out = tmp_path / "study"
    arguments = ("--sizes", 3, 6, "--seeds", 0, "--updates", 1, "--batch-size", 2,
                 "--validation-count", 1, "--test-count", 1, "--solver-seconds", 0.05,
                 "--benchmark-dir", benchmarks, "--out", out)
    result = run_module(MODULE, *arguments)
    assert result.returncode == 0, result.stderr
    assert "Completed study" in result.stdout
    data = pd.read_csv(out / "reinforce_results.csv")
    assert set(data.suite) == {"generated_3x3", "generated_6x6", "small_benchmarks", "ft06", "la01_la05_transfer"}
    assert len(data) == 45
    assert "taillard_demo" not in set(data.instance)
    assert not data.duplicated(["suite", "instance", "method", "seed"]).any()
    assert np.isfinite(data[["net_revenue", "weighted_tardiness", "makespan"]]).all().all()
    refs = data.drop_duplicates(["suite", "instance"])
    for _, ref in refs.iterrows():
        rows = data[(data.suite == ref.suite) & (data.instance == ref.instance)]
        assert len(rows) == 9
        assert (rows.makespan_status == ref.makespan_status).all()
        assert (rows.revenue_status == ref.revenue_status).all()
        assert ref.makespan_optimal == (ref.makespan_status == "OPTIMAL")
        assert ref.revenue_optimal_scaled == (ref.revenue_status == "OPTIMAL")
        if pd.notna(ref.revenue_reference) and abs(ref.revenue_reference) > 1e-9:
            np.testing.assert_allclose(rows.revenue_gap_percent,
                100 * (ref.revenue_reference - rows.net_revenue) / abs(ref.revenue_reference))
        else:
            assert rows.revenue_gap_percent.isna().all()
    summary = pd.read_csv(out / "reinforce_comparison.csv")
    for _, row in summary.iterrows():
        raw = data[(data.suite == row.suite) & (data.method == row.method)]
        assert row.net_revenue_mean == pytest.approx(raw.net_revenue.mean())
        assert pd.isna(row.net_revenue_std)  # One run is not evidence of zero variance.
    assert set(p.name for p in out.iterdir()) == {"reinforce_results.csv", "reinforce_comparison.csv"}
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    again = run_module(MODULE, *arguments)
    assert again.returncode != 0 and "already exist" in again.stderr
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_explicit_missing_benchmark_directory_fails(run_module, tmp_path):
    out = tmp_path / "bad_study"
    result = run_module(MODULE, "--sizes", 2, "--seeds", 0,
        "--updates", 1, "--batch-size", 2, "--validation-count", 1, "--test-count", 1,
        "--benchmark-dir", tmp_path / "does_not_exist", "--out", out)
    assert result.returncode != 0
    assert not out.exists()
