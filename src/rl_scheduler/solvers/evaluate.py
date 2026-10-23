
"""Compare CP-SAT optimal makespan with dispatch-rule baselines."""

from pathlib import Path

import pandas as pd

from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.solvers.cp_sat_solver import solve_min_makespan


def main():
    results = []

    for benchmark in load_benchmark_instances():
        name = benchmark["name"]
        instance = benchmark["instance"]

        exact = solve_min_makespan(instance, time_limit_seconds=30)
        optimal_makespan = exact["makespan"]

        results.append({
            "benchmark": name,
            "method": "CP-SAT",
            "makespan": optimal_makespan,
            "optimal": exact["optimal"],
            "gap_percent": 0.0 if exact["optimal"] else None,
        })

        for rule_name, rule in DISPATCH_RULES.items():
            env = JobShopEnv(instance)
            metrics = run_episode(env, rule, seed=42)

            makespan = metrics["makespan"]
            gap = (
                100 * (makespan - optimal_makespan) / optimal_makespan
                if exact["optimal"] and optimal_makespan
                else None
            )

            results.append({
                "benchmark": name,
                "method": rule_name.upper(),
                "makespan": makespan,
                "optimal": False,
                "gap_percent": gap,
            })

    df = pd.DataFrame(results)
    df["gap_percent"] = df["gap_percent"].round(2)

    print(df.to_string(index=False))

    output_path = Path("results/solver_comparison.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print("\nSaved results to results/solver_comparison.csv")


if __name__ == "__main__":
    main()
