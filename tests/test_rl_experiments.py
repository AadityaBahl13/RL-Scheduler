"""End-to-end experiment integrity, without expensive training."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from rl_scheduler.agents.experiments import gaps, run_study, summarize


def test_pipeline_separates_data_and_selects_on_validation(tmp_path):
    out = tmp_path / "study"
    out.mkdir()
    (out / "baseline_results.csv").write_text("existing results\n")
    run_study(out=out, updates=2, batch_size=2, seeds=(0, 1), sizes=(2,),
              validation_count=2, test_count=2, solver_seconds=2)
    results = pd.read_csv(out / "reinforce_results.csv")
    assert (results.data_seed + results.training_updates * results.batch_size <= results.validation_seed).all()
    assert (results.validation_seed + results.validation_count <= results.test_seed).all()
    assert set(results.instance) == {"gen_2x2_2000000", "gen_2x2_2000001"}
    assert set(results.method) == {"random", "spt", "edd", "mwkr", "fifo",
                                   "reinforce_dense", "reinforce_sparse", "initial_dense", "initial_sparse"}
    learned = results[results.method.str.startswith("reinforce_")]
    assert learned.selected_update.between(0, 2).all()
    assert (learned.training_size == 2).all()
    assert set(p.name for p in out.iterdir()) == {"baseline_results.csv", "reinforce_results.csv", "reinforce_comparison.csv"}
    assert (out / "baseline_results.csv").read_text() == "existing results\n"
    assert results.makespan_optimal.all()
    with pytest.raises(ValueError, match="already exist"):
        run_study(out=out)


def test_incumbent_gaps_keep_sign_and_handle_missing_zero_negative_revenue():
    row = dict(makespan=8, net_revenue=-5)
    ref = dict(makespan_reference=10, revenue_reference=-10, revenue_optimal_scaled=False)
    result = gaps(row, ref)
    assert result["makespan_gap_percent"] == -20
    assert result["revenue_gap_percent"] == -50
    assert result["revenue_optimal_scaled"] is False
    ref.update(makespan_reference=None, revenue_reference=0)
    result = gaps(row, ref)
    assert result["makespan_gap_percent"] is None
    assert result["revenue_gap_percent"] is None
    assert result["revenue_gap"] == 5
    ref["revenue_reference"] = None
    assert gaps(row, ref)["revenue_gap"] is None


def test_summary_variability_is_across_seed_means():
    rows = []
    for seed, values in [(0, [0, 10]), (1, [10, 20])]:
        for revenue in values:
            rows.append(dict(suite="test", method="rl", seed=seed,
                net_revenue=revenue, weighted_tardiness=0, makespan=1,
                revenue_gap_percent=None, makespan_gap_percent=0))
    summary = summarize(rows).iloc[0]
    assert summary.net_revenue_mean == 10
    assert summary.net_revenue_std == pytest.approx(np.std([5, 15], ddof=1))
    assert summary.net_revenue_count == 2
    assert summary.revenue_gap_percent_count == 0


def test_invalid_study_config_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_study(out=tmp_path, seeds=(0, 0))
    with pytest.raises(ValueError, match="overlap"):
        run_study(out=tmp_path, updates=1000000)


def test_explicit_empty_benchmark_directory_is_not_replaced_with_demo(tmp_path):
    benchmarks = tmp_path / "empty_benchmarks"
    benchmarks.mkdir()
    out = tmp_path / "study"
    with pytest.raises(ValueError, match="No usable benchmark"):
        run_study(out=out, benchmark_dir=benchmarks)
    assert not out.exists()
