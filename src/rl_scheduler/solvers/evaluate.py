"""Compare CP-SAT optima with multi-seed dispatch-rule baselines.

For every benchmark two exact models are solved:

- ``CP-SAT`` minimizes makespan (comparable to published best-known values);
- ``CP-SAT-WT`` minimizes total weighted tardiness, i.e. maximizes net revenue.

Each method is then reported with its gap on both objectives:

- ``mean_gap_percent``: makespan gap to the ``CP-SAT`` makespan optimum;
- ``revenue_gap_percent``: net-revenue gap to the best ``CP-SAT-WT`` schedule,
  ``100 * (best - revenue) / |best|``.

The makespan gap is left empty when CP-SAT did not prove optimality. The
revenue gap is always measured against the best schedule CP-SAT-WT found within
the time limit; ``revenue_proved_optimal`` says whether that reference is the
true optimum or only a time-limited incumbent (as on larger instances).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import (
    best_known_makespan,
    load_benchmark_instances,
    load_best_known,
)
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.solvers.cp_sat_solver import (
    schedule_metrics,
    solve_min_makespan,
    solve_min_weighted_tardiness,
)


def _gap(value, reference, proved, higher_is_better=False):
    if not proved or reference is None or value is None:
        return None
    if higher_is_better:
        return 100 * (reference - value) / abs(reference) if reference != 0 else None
    return 100 * (value - reference) / reference if reference > 0 else None


def _completion_times(schedule):
    completion = {}
    for item in schedule:
        completion[item["job_id"]] = max(completion.get(item["job_id"], 0), item["end"])
    return completion


def evaluate(
    data_dir: str | None = None,
    seeds: int = 5,
    output: str = "results/solver_comparison.csv",
    time_limit_seconds: float = 30.0,
) -> pd.DataFrame:
    """Compare both CP-SAT models with dispatch rules averaged over multiple seeds."""
    if seeds < 1:
        raise ValueError("seeds must be at least 1.")

    best_known = load_best_known()
    rows = []

    for benchmark in load_benchmark_instances(data_dir):
        name = benchmark["name"]
        instance = benchmark["instance"]

        exact = solve_min_makespan(instance, time_limit_seconds=time_limit_seconds)
        exact_wt = solve_min_weighted_tardiness(instance, time_limit_seconds=time_limit_seconds)
        opt_makespan, makespan_proved = exact["makespan"], exact["optimal"]
        best_revenue, revenue_proved = exact_wt["net_revenue"], exact_wt["optimal"]
        context = {
            "benchmark": name,
            "num_jobs": instance.num_jobs,
            "num_machines": instance.num_machines,
            "best_known_makespan": best_known_makespan(name, best_known),
            "solver_proved_optimal": makespan_proved,
            "revenue_proved_optimal": revenue_proved,
        }

        benchmark_rows = []
        makespan_metrics = (
            schedule_metrics(instance, _completion_times(exact["schedule"]))
            if exact["schedule"]
            else {}
        )
        for method, status, metrics in (
            ("CP-SAT", exact["status"], makespan_metrics),
            ("CP-SAT-WT", exact_wt["status"], exact_wt),
        ):
            benchmark_rows.append(
                {
                    **context,
                    "method": method,
                    "status": status,
                    "seed": 0,
                    "makespan": metrics.get("makespan"),
                    "net_revenue": metrics.get("net_revenue"),
                }
            )

        for rule_name, rule in DISPATCH_RULES.items():
            for seed in range(seeds):
                env = JobShopEnv(instance)
                run_episode(env, rule, seed=seed)
                metrics = schedule_metrics(instance, env.simulator.job_completion_times)
                benchmark_rows.append(
                    {
                        **context,
                        "method": rule_name.upper(),
                        "status": "COMPLETED",
                        "seed": seed,
                        "makespan": metrics["makespan"],
                        "net_revenue": metrics["net_revenue"],
                    }
                )

        for row in benchmark_rows:
            row["gap_percent"] = _gap(row["makespan"], opt_makespan, makespan_proved)
            row["matched_optimum"] = (
                row["makespan"] == opt_makespan if makespan_proved else None
            )
            row["revenue_gap_percent"] = _gap(
                row["net_revenue"],
                best_revenue,
                proved=best_revenue is not None,
                higher_is_better=True,
            )
        rows.extend(benchmark_rows)

    raw = pd.DataFrame(rows)
    summary = raw.groupby(["benchmark", "method"], as_index=False, sort=False).agg(
        num_jobs=("num_jobs", "first"),
        num_machines=("num_machines", "first"),
        status=("status", "first"),
        seeds_evaluated=("seed", "count"),
        best_known_makespan=("best_known_makespan", "first"),
        mean_makespan=("makespan", "mean"),
        solver_proved_optimal=("solver_proved_optimal", "first"),
        matched_optimum=("matched_optimum", "mean"),
        mean_gap_percent=("gap_percent", "mean"),
        mean_net_revenue=("net_revenue", "mean"),
        revenue_proved_optimal=("revenue_proved_optimal", "first"),
        revenue_gap_percent=("revenue_gap_percent", "mean"),
    )
    for column in ("mean_makespan", "mean_gap_percent", "mean_net_revenue", "revenue_gap_percent"):
        summary[column] = summary[column].astype(float).round(2)
    summary["matched_optimum"] = summary["matched_optimum"].astype(float).round(3)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)

    print(f"\nMean results across {seeds} seeds:")
    print(summary.to_string(index=False))
    print(f"\nSummary saved to {output_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", default="results/solver_comparison.csv")
    parser.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args()

    evaluate(args.data_dir, args.seeds, args.output, args.time_limit)
