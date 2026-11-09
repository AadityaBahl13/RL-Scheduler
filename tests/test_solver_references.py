"""Experiment-layer treatment of exact, time-limited, and missing solver results."""

import pytest

pytest.importorskip("torch")
from rl_scheduler.agents import experiments
from rl_scheduler.data.benchmark_loader import create_demo_instance


@pytest.mark.parametrize("status,optimal,value", [
    ("OPTIMAL", True, 12), ("FEASIBLE", False, 15), ("UNKNOWN", False, None),
])
def test_reference_preserves_solver_status_and_missing_incumbents(monkeypatch, status, optimal, value):
    def makespan(instance, *, time_limit_seconds, workers):
        assert workers == 1 and time_limit_seconds == 0.1
        return {"makespan": value, "status": status, "optimal": optimal}

    def tardiness(instance, *, time_limit_seconds, workers):
        return {"net_revenue": value, "total_weighted_tardiness": value,
                "status": status, "optimal": optimal}

    monkeypatch.setattr(experiments, "solve_min_makespan", makespan)
    monkeypatch.setattr(experiments, "solve_min_weighted_tardiness", tardiness)
    ref = experiments.reference(create_demo_instance(), 0.1)
    assert ref["makespan_status"] == ref["revenue_status"] == status
    assert ref["makespan_optimal"] is optimal
    assert ref["revenue_optimal_scaled"] is optimal
    assert ref["makespan_reference"] == ref["revenue_reference"] == value
