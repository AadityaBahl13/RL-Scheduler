"""Evaluate small-trained REINFORCE policies on larger generated and published shops."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from rl_scheduler.agents.experiments import gaps, load_policy, reference
from rl_scheduler.agents.reinforce import evaluate, metrics, train
from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import best_known_makespan, load_benchmark_instances
from rl_scheduler.data.generator import generate_instances
from rl_scheduler.envs.job_shop_env import JobShopEnv


def evaluation_suites(test_count: int, data_dir: Path) -> dict:
    """Fresh generated test seeds plus a fixed, predeclared benchmark sample."""
    suites = {
        f"generated_{jobs}x{machines}": generate_instances(
            test_count, jobs, machines, seed=3000000
        )
        for jobs, machines in ((3, 3), (6, 6), (10, 5), (10, 10))
    }
    published = {b["name"]: b["instance"] for directory in ("or_library", "taillard")
                 for b in load_benchmark_instances(data_dir / directory)}
    groups = {
        "ft06": ["ft06"],
        "la01_la05": [f"la{i:02d}" for i in range(1, 6)],
        "ta01_ta05": [f"ta{i:02d}" for i in range(1, 6)],
        "ta11_ta15": [f"ta{i:02d}" for i in range(11, 16)],
    }
    for group, names in groups.items():
        missing = set(names) - published.keys()
        if missing:
            raise ValueError(f"Missing requested benchmarks: {sorted(missing)}")
        suites[group] = [published[name] for name in names]
    return suites


def run_study(
    *, out: str | Path = "results", updates: int = 200, batch_size: int = 16,
    seeds: tuple[int, ...] = (0, 1, 2), sizes: tuple[int, ...] = (3, 6),
    validation_count: int = 30, test_count: int = 20, solver_seconds: float = 2,
    data_dir: str | Path | None = None,
) -> None:
    if (min(updates, validation_count, test_count) < 1 or batch_size < 2
            or not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds)
            or not sizes or min(sizes) < 1 or len(set(sizes)) != len(sizes)
            or not np.isfinite(solver_seconds) or solver_seconds <= 0):
        raise ValueError("Use positive counts, finite solver time, and unique seeds/sizes")
    if updates * batch_size > 1000000 or validation_count > 2000000:
        raise ValueError("Training, validation, and test ranges must not overlap")
    data_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parents[3] / "data"
    suites = evaluation_suites(test_count, data_dir)
    out = Path(out)
    paths = [out / "generalization_results.csv", out / "training_progress.csv"]
    if any(path.exists() for path in paths):
        raise ValueError("Output files already exist; choose another output directory")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows, progress, refs = [], [], {}
    settings = dict(training_updates=updates, batch_size=batch_size,
                    validation_count=validation_count, test_count=test_count,
                    data_seed=0, validation_seed=1000000, test_seed=3000000,
                    solver_seconds=solver_seconds, learning_rate=0.001, entropy_coef=0.01,
                    torch_version=str(torch.__version__), numpy_version=np.__version__)

    def record(suite, instance, measured, method, seed, size=None, selected=None):
        row = dict(suite=suite, instance=instance.name, method=method, seed=seed,
                   training_size=size, selected_update=selected,
                   test_jobs=instance.num_jobs, test_machines=instance.num_machines,
                   gross_revenue=sum(j.revenue for j in instance.jobs), **measured)
        row = gaps(row, refs[(suite, instance.name)])
        published = row["published_makespan"]
        row["published_gap_percent"] = (
            100 * (row["makespan"] - published) / published if published else None
        )
        rows.append({**row, **settings})

    for suite, instances in suites.items():
        print(f"Solving references: {suite} ({len(instances)} instances)", flush=True)
        for instance in instances:
            ref = reference(instance, solver_seconds)
            ref["published_makespan"] = best_known_makespan(instance.name)
            refs[(suite, instance.name)] = ref
            for name, rule in DISPATCH_RULES.items():
                for seed in seeds if name == "random" else (0,):
                    env = JobShopEnv(instance, reward_mode="dense")
                    run_episode(env, rule, seed=seed)
                    record(suite, instance, metrics(env), name, seed)
    for size in sizes:
        for mode in ("dense", "sparse"):
            for seed in seeds:
                print(f"Training REINFORCE: {size}x{size}, {mode}, seed {seed}", flush=True)
                with TemporaryDirectory(prefix="scheduler-transfer-") as temporary:
                    train(updates=updates, batch_size=batch_size, jobs=size, machines=size,
                          seed=seed, data_seed=0, validation_seed=1000000,
                          validation_count=validation_count, reward_mode=mode, out=temporary)
                    curve = pd.read_csv(Path(temporary) / "validation_curve.csv")
                    for row in curve.to_dict("records"):
                        progress.append(dict(training_size=size, reward_mode=mode,
                                             seed=seed, **row, **settings))
                    policy, checkpoint = load_policy(Path(temporary) / "best_policy.pt")
                # Freeze the selected policy; no fine-tuning on any test size.
                for suite, instances in suites.items():
                    measured = evaluate(policy, instances, include_baselines=False)
                    for instance, row in zip(instances, measured):
                        record(suite, instance,
                               {key: row[key] for key in ("net_revenue", "makespan", "weighted_tardiness")},
                               f"reinforce_{mode}", seed, size, checkpoint["update"])
                pd.DataFrame(rows).to_csv(paths[0], index=False)
                pd.DataFrame(progress).to_csv(paths[1], index=False)
    print(f"Completed generalization comparison: {paths[0]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results")
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 6])
    parser.add_argument("--validation-count", type=int, default=30)
    parser.add_argument("--test-count", type=int, default=20)
    parser.add_argument("--solver-seconds", type=float, default=2)
    parser.add_argument("--data-dir")
    run_study(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
