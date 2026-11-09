"""Regression tests for the environment, baseline, and solver evaluation CLIs."""

import pandas as pd
import pytest


def test_environment_check_cli(run_module):
    result = run_module("rl_scheduler.envs.check_env")
    assert result.returncode == 0, result.stderr
    assert "Environment check passed." in result.stdout


@pytest.mark.parametrize("module,solver", [
    ("rl_scheduler.baselines.evaluate", False),
    ("rl_scheduler.solvers.evaluate", True),
])
def test_evaluation_cli_writes_expected_methods(module, solver, run_module, demo_data_dir, tmp_path):
    out = tmp_path / "nested" / "comparison.csv"
    args = ["--data-dir", demo_data_dir, "--seeds", 2, "--output", out]
    if solver:
        args += ["--time-limit", 2]
    result = run_module(module, *args)
    assert result.returncode == 0, result.stderr
    saved = pd.read_csv(out)
    assert set(saved.benchmark) == {"or_library_demo", "taillard_demo"}
    if solver:
        assert len(saved) == 14
        assert set(saved.method) == {"CP-SAT", "CP-SAT-WT", "RANDOM", "SPT", "EDD", "MWKR", "FIFO"}
        exact = saved[saved.method == "CP-SAT"]
        assert exact.solver_proved_optimal.all()
        assert (exact.mean_makespan == 11).all()
        assert (exact.mean_gap_percent == 0).all()
    else:
        assert len(saved) == 20
        assert set(saved.rule) == {"random", "spt", "edd", "mwkr", "fifo"}
        assert (saved.makespan >= 11).all()
