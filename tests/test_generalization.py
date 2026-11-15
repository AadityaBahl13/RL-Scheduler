"""Fresh splits, cross-size evaluation, and reference retention for transfer runs."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from rl_scheduler.agents import generalization
from rl_scheduler.data.generator import generate_instances


def test_transfer_runs_use_frozen_policies_and_keep_learning_curves(tmp_path, monkeypatch):
    monkeypatch.setattr(generalization, "evaluation_suites", lambda count, root: {
        "generated_2x2": generate_instances(count, 2, 2, seed=3000000),
        "generated_4x3": generate_instances(count, 4, 3, seed=3000000),
    })
    generalization.run_study(out=tmp_path, updates=1, batch_size=2, sizes=(2,), seeds=(0,),
                             validation_count=2, test_count=2, solver_seconds=1)
    rows = pd.read_csv(tmp_path / "generalization_results.csv")
    learned = rows[rows.method.str.startswith("reinforce_")]
    assert len(learned) == 8
    assert set(learned.test_jobs) == {2, 4}
    assert set(learned.training_size) == {2}
    assert (rows.test_seed == 3000000).all()
    assert rows.revenue_status.notna().all()
    np.testing.assert_allclose(rows.net_revenue + rows.weighted_tardiness, rows.gross_revenue)
    curves = pd.read_csv(tmp_path / "training_progress.csv")
    assert set(curves['update']) == {0, 1}
    for mode in ("dense", "sparse"):
        selected = curves[curves.reward_mode == mode].sort_values('update')
        best = selected.loc[selected.net_revenue.idxmax(), 'update']
        assert (learned[learned.method == f"reinforce_{mode}"].selected_update == best).all()
    with pytest.raises(ValueError, match="already exist"):
        generalization.run_study(out=tmp_path)


def test_default_suites_include_real_taillard_and_fresh_generated_cases():
    from pathlib import Path

    suites = generalization.evaluation_suites(2, Path(__file__).resolve().parents[1] / "data")
    assert len(suites) == 8
    for name, dimensions in (("ta01_ta05", (15, 15)), ("ta11_ta15", (20, 15))):
        assert len(suites[name]) == 5
        assert {(i.num_jobs, i.num_machines) for i in suites[name]} == {dimensions}
        assert all(generalization.best_known_makespan(i.name) for i in suites[name])
    assert [i.name for i in suites['generated_3x3']] == [
        'gen_3x3_3000000', 'gen_3x3_3000001']
