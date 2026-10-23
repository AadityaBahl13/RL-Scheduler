
"""Compare CP-SAT optimal makespan with multi-seed dispatch-rule baselines."""

import argparse
from pathlib import Path

import pandas as pd

from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.solvers.cp_sat_solver import solve_min_makespan


def evaluate(
    data_dir: str | None = None,
    seeds: int = 5,
    output: str = "results/solver_comparison.csv",
) -> pd.DataFrame:
    """Compare CP-SAT with dispatch rules averaged over multiple seeds."""
    if seeds < 1:
        raise ValueError("seeds must be at least 1.")

    results = []

    for benchmark in load_benchmark_instances(data_dir):
        name = benchmark["name"]
        instance = benchmark["instance"]

        exact = solve_min_makespan(instance, time_limit_seconds=30)
        optimal_makespan = exact["makespan"]
        solver_proved_optimal = exact["optimal"]

        results.append({
            "benchmark": name,
            "method": "CP-SAT",
            "status": exact["status"],
            "seeds_evaluated": 1,
            "mean_makespan": optimal_makespan,
            "solver_proved_optimal": solver_proved_optimal,
            "matched_optimum": (
                True if solver_proved_optimal else None
            ),
            "mean_gap_percent": (
                0.0 if solver_proved_optimal else None
            ),
        })

        for rule_name, rule in DISPATCH_RULES.items():
            for seed in range(seeds):
                env = JobShopEnv(instance)
                metrics = run_episode(env, rule, seed=seed)
                makespan = metrics["makespan"]

                gap = (
                    100 * (makespan - optimal_makespan) / optimal_makespan
                    if solver_proved_optimal
                    and optimal_makespan is not None
                    and optimal_makespan > 0
                    else None
                )

                results.append({
                    "benchmark": name,
                    "method": rule_name.upper(),
                    "status": "COMPLETED",
                    "seed": seed,
                    "makespan": makespan,
                    "gap_percent": gap,
                    "solver_proved_optimal": solver_proved_optimal,
                    "matched_optimum": (
                        makespan == optimal_makespan
                        if solver_proved_optimal
                        and optimal_makespan is not None
                        else None
                    ),
                })

    raw_results = pd.DataFrame(results)
    rule_results = raw_results[raw_results["method"] != "CP-SAT"].copy()

    summary = (
        rule_results.groupby(["benchmark", "method"], as_index=False)
        .agg(
            status=("status", "first"),
            seeds_evaluated=("seed", "count"),
            mean_makespan=("makespan", "mean"),
            solver_proved_optimal=("solver_proved_optimal", "first"),
            matched_optimum=("matched_optimum", "mean"),
            mean_gap_percent=("gap_percent", "mean"),
        )
    )

    cp_sat_results = raw_results[raw_results["method"] == "CP-SAT"].copy()
    summary = pd.concat([cp_sat_results, summary], ignore_index=True)

    summary["mean_makespan"] = summary["mean_makespan"].round(2)
    summary["matched_optimum"] = summary["matched_optimum"].round(3)
    summary["mean_gap_percent"] = summary["mean_gap_percent"].round(2)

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
    parser.add_argument(
        "--output", default="results/solver_comparison.csv"
    )
    args = parser.parse_args()

    evaluate(args.data_dir, args.seeds, args.output)
