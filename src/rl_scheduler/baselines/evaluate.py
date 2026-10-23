
"""Evaluate classical dispatching rules on job-shop benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances
from rl_scheduler.envs.job_shop_env import JobShopEnv


def evaluate(
    data_dir: str | None = None,
    seeds: int = 5,
    output: str = "results/baseline_results.csv",
) -> pd.DataFrame:
    """Evaluate each dispatching rule on every available benchmark."""
    if seeds < 1:
        raise ValueError("seeds must be at least 1.")

    benchmarks = load_benchmark_instances(data_dir)
    rows = []

    for benchmark in benchmarks:
        instance = benchmark["instance"]

        for rule_name, rule in DISPATCH_RULES.items():
            for seed in range(seeds):
                env = JobShopEnv(instance)
                metrics = run_episode(env, rule, seed=seed)

                rows.append(
                    {
                        "benchmark": benchmark["name"],
                        "rule": rule_name,
                        "seed": seed,
                        "num_jobs": instance.num_jobs,
                        "num_machines": instance.num_machines,
                        **metrics,
                    }
                )

    results = pd.DataFrame(rows)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    summary = (
        results.groupby(["benchmark", "rule"])
        [["makespan", "total_tardiness", "total_reward"]]
        .mean()
        .round(3)
    )

    print("\nMean metrics across seeds:")
    print(summary.to_string())
    print(f"\nFull results saved to {output_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--output", default="results/baseline_results.csv"
    )
    args = parser.parse_args()

    evaluate(args.data_dir, args.seeds, args.output)
