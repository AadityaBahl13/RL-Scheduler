"""Reproduce the REINFORCE comparison study: python -m rl_scheduler.agents.experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from rl_scheduler.agents.reinforce import DispatchPolicy, evaluate, train, write_csv
from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances, load_best_known
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv
from rl_scheduler.solvers.cp_sat_solver import solve_min_makespan, solve_min_weighted_tardiness


def load_policy(path: str | Path) -> tuple[DispatchPolicy, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy = DispatchPolicy(checkpoint["hidden_size"])
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy, checkpoint


def reference(instance, time_limit: float) -> dict:
    """Keep solver status separate from incumbents; never call a timeout optimal."""
    ms = solve_min_makespan(instance, time_limit_seconds=time_limit, workers=1)
    wt = solve_min_weighted_tardiness(instance, time_limit_seconds=time_limit, workers=1)
    return {
        "instance": instance.name,
        "makespan_reference": ms["makespan"],
        "makespan_status": ms["status"],
        "makespan_optimal": ms["optimal"],
        "revenue_reference": wt["net_revenue"],
        "weighted_tardiness_reference": wt["total_weighted_tardiness"],
        "revenue_status": wt["status"],
        "revenue_optimal_scaled": wt["optimal"],
        "penalty_scale": 1000,
        "published_makespan": load_best_known().get(instance.name, {}).get("optimum"),
    }


def gaps(row: dict, ref: dict) -> dict:
    """Signed incumbent gaps; undefined percentages remain blank, not zero."""
    ms, revenue = ref["makespan_reference"], ref["revenue_reference"]
    return {
        **row,
        **ref,
        "makespan_gap_percent": 100 * (row["makespan"] - ms) / ms if ms else None,
        "revenue_gap": revenue - row["net_revenue"] if revenue is not None else None,
        "revenue_gap_percent": (
            100 * (revenue - row["net_revenue"]) / abs(revenue)
            if revenue is not None and abs(revenue) > 1e-9 else None
        ),
    }


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Aggregate instances within a run first, then report variation across seeds.

    Deterministic rules have one run. Random and RL have several runs. Seed std
    is not an instance-level confidence interval, and is undefined for one run.
    """
    frame = pd.DataFrame(rows)
    keys = ["suite", "method", "seed"]
    measures = [
        "net_revenue", "weighted_tardiness", "makespan",
        "revenue_gap_percent", "makespan_gap_percent",
    ]
    per_run = frame.groupby(keys)[measures].mean()
    result = per_run.groupby(["suite", "method"]).agg(["mean", "std", "count"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    return result.reset_index()


def run_study(
    *,
    out: str | Path = "results",
    updates: int = 200,
    batch_size: int = 16,
    seeds: tuple[int, ...] = (0, 1, 2),
    validation_count: int = 30,
    test_count: int = 20,
    solver_seconds: float = 5.0,
    benchmark_dir: str | Path | None = None,
    sizes: tuple[int, ...] = (3, 6),
) -> None:
    """Train both reward modes and compare selected policies on held-out instances."""
    if (
        not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0
        or not sizes or len(set(sizes)) != len(sizes) or min(sizes) < 1
        or min(updates, validation_count, test_count) < 1 or batch_size < 2
        or not np.isfinite(solver_seconds) or solver_seconds <= 0
    ):
        raise ValueError("Need unique nonnegative seeds, positive sizes/counts/time, batch_size >= 2")
    # Fixed, explicitly separated data streams; optimizer seeds do not change data.
    train_seed, validation_seed, test_seed = 0, 1000000, 2000000
    if updates * batch_size > validation_seed or validation_count > test_seed - validation_seed:
        raise ValueError("Requested data ranges overlap")
    if benchmark_dir is not None and not Path(benchmark_dir).expanduser().is_dir():
        raise ValueError(f"Benchmark directory does not exist: {benchmark_dir}")
    benchmarks = load_benchmark_instances(benchmark_dir)
    if benchmark_dir is not None and all(b["source"] == "demo" for b in benchmarks):
        raise ValueError(f"No usable benchmark files in {benchmark_dir}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Other evaluations can share the folder, but never overwrite this study.
    if any((out / name).exists() for name in ("reinforce_results.csv", "reinforce_comparison.csv")):
        raise ValueError(f"REINFORCE results already exist in {out}; choose another output directory")
    settings = {
        "training_updates": updates,
        "batch_size": batch_size,
        "validation_count": validation_count,
        "test_count": test_count,
        "solver_seconds": solver_seconds,
        "data_seed": train_seed,
        "validation_seed": validation_seed,
        "test_seed": test_seed,
        "learning_rate": 0.001,
        "entropy_coef": 0.01,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
    }
    torch.set_num_threads(1)
    results, references = [], []
    # Avoid counting the identical demo in both OR-Library and Taillard formats.
    benchmarks = [b["instance"] for b in benchmarks if b["name"] != "taillard_demo"]
    suites = {}
    for size in sizes:
        instances = [generate_instance(size, size, test_seed + i) for i in range(test_count)]
        suites[f"generated_{size}x{size}"] = (size, instances)
    if 3 in sizes:
        small = [b for b in benchmarks if b.num_jobs <= 5 and b.num_machines <= 3]
        if small:
            suites["small_benchmarks"] = (3, small)
    if 6 in sizes:
        ft06 = [b for b in benchmarks if b.name == "ft06"]
        if ft06:
            suites["ft06"] = (6, ft06)
        lawrence = [b for b in benchmarks if b.name in {f"la0{i}" for i in range(1, 6)}]
        if lawrence:
            suites["la01_la05_transfer"] = (6, lawrence)
    for suite, (_, instances) in suites.items():
        for instance in instances:
            print(f"Solving references: {suite}/{instance.name}", flush=True)
            ref = reference(instance, solver_seconds)
            references.append({"suite": suite, **ref})
            for name, rule in DISPATCH_RULES.items():
                for seed in seeds if name == "random" else (0,):
                    env = JobShopEnv(instance, reward_mode="dense")
                    run_episode(env, rule, seed=seed)
                    sim = env.simulator
                    row = {
                        "suite": suite,
                        "method": name,
                        "seed": seed,
                        "net_revenue": sim.net_revenue,
                        "weighted_tardiness": sim.total_weighted_tardiness,
                        "makespan": sim.makespan,
                        "training_size": None,
                        "selected_update": None,
                    }
                    results.append(gaps(row, ref))
    refs = {(r["suite"], r["instance"]): r for r in references}
    for size in sizes:
        for mode in ("dense", "sparse"):
            for seed in seeds:
                print(f"Training {size}x{size}, {mode}, seed {seed}", flush=True)
                # Checkpoints and diagnostics are only needed during selection.
                # Keep them temporary so a comparison produces two CSV files.
                with TemporaryDirectory(prefix="rl-scheduler-") as temporary:
                    run_dir = Path(temporary)
                    train(
                        updates=updates, batch_size=batch_size, jobs=size, machines=size,
                        seed=seed, data_seed=train_seed, validation_seed=validation_seed,
                        validation_count=validation_count, reward_mode=mode, out=run_dir,
                    )
                    policy, checkpoint = load_policy(run_dir / "best_policy.pt")
                # Initialization is evaluated on the same test cases to measure learning.
                torch.manual_seed(seed)
                initial = DispatchPolicy()
                for suite, (train_size, instances) in suites.items():
                    if train_size != size:
                        continue
                    for label, model in [(f"reinforce_{mode}", policy), (f"initial_{mode}", initial)]:
                        for row in evaluate(model, instances, include_baselines=False):
                            row.update(
                                suite=suite, method=label, seed=seed, training_size=size,
                                selected_update=checkpoint["update"] if label.startswith("reinforce_") else 0,
                            )
                            results.append(gaps(row, refs[(suite, row["instance"])]))
    for row in results:
        row.update(settings)
    write_csv(out / "reinforce_results.csv", results)
    summary = summarize(results)
    summary.to_csv(out / "reinforce_comparison.csv", index=False)
    print(summary[["suite", "method", "net_revenue_mean", "makespan_mean"]].to_string(index=False))
    print(f"Completed study: {out / 'reinforce_comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results")
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 6])
    parser.add_argument("--validation-count", type=int, default=30)
    parser.add_argument("--test-count", type=int, default=20)
    parser.add_argument("--solver-seconds", type=float, default=5)
    parser.add_argument("--benchmark-dir")
    run_study(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
