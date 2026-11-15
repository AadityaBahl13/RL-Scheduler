"""Optional Maskable PPO comparison: ``python -m rl_scheduler.agents.maskable_ppo``."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv


class GeneratedInstanceEnv(gym.Env):
    """Gymnasium adapter that supplies a fresh generated instance each episode."""

    def __init__(self, size: int, data_seed: int, reward_mode: str):
        self.size = size
        self.data_seed = data_seed
        self.reward_mode = reward_mode
        self.episode = 0
        self.env = JobShopEnv(generate_instance(size, size, data_seed), reward_mode=reward_mode)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        instance = generate_instance(self.size, self.size, self.data_seed + self.episode)
        self.episode += 1
        self.env = JobShopEnv(instance, reward_mode=self.reward_mode)
        return self.env.reset(seed=seed)

    def step(self, action):
        return self.env.step(action)

    def action_masks(self):
        return self.env.action_masks()


def _evaluate_policy(model, instance) -> dict:
    env = JobShopEnv(instance, reward_mode="dense")
    obs, _ = env.reset()
    while not env.simulator.done:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(action))
        if terminated or truncated:
            break
    sim = env.simulator
    return {
        "makespan": sim.makespan,
        "weighted_tardiness": sim.total_weighted_tardiness,
        "net_revenue": sim.net_revenue,
    }


def run_study(
    *, out: str | Path = "results/ppo", episodes: int = 3200,
    seeds: tuple[int, ...] = (0, 1, 2), test_count: int = 20,
    benchmark_dir: str | Path | None = None, sizes: tuple[int, ...] = (3, 6),
    reward_mode: str = "dense", reinforce_results: str | Path = "results/reinforce_results.csv",
) -> None:
    """Train masked PPO policies and compare them with the dispatch rules.

    The episode budget matches REINFORCE (200 updates × 16 episodes). PPO
    uses gamma=1 so its return follows the project’s undiscounted revenue.
    """
    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional PPO dependencies with `pip install -e '.[ppo]'`."
        ) from exc
    if (not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0
            or not sizes or len(set(sizes)) != len(sizes) or min(sizes) < 1
            or episodes < 1 or test_count < 1 or reward_mode not in {"dense", "sparse"}):
        raise ValueError("Use positive counts, unique nonnegative seeds, and dense or sparse reward")
    if benchmark_dir is not None and not Path(benchmark_dir).expanduser().is_dir():
        raise ValueError(f"Benchmark directory does not exist: {benchmark_dir}")
    loaded = load_benchmark_instances(benchmark_dir)
    benchmarks = [b["instance"] for b in loaded if b["name"] != "taillard_demo"]
    # The loader substitutes the built-in demo when a directory has no usable files,
    # so an explicit directory must contribute at least one real file.
    if benchmark_dir is not None and (
        not benchmarks or all(b["source"] == "demo" for b in loaded)
    ):
        raise ValueError(f"No usable benchmark files in {benchmark_dir}")
    suites = {}
    for size in sizes:
        test_instances = [generate_instance(size, size, 2000000 + i) for i in range(test_count)]
        suites[f"generated_{size}x{size}"] = (size, test_instances)
    if 3 in sizes:
        small = [b for b in benchmarks if b.num_jobs == 3 and b.num_machines == 3]
        if small:
            suites["small_benchmarks"] = (3, small)
    if 6 in sizes:
        ft06 = [b for b in benchmarks if b.name == "ft06"]
        la = [b for b in benchmarks if b.name in {f"la0{i}" for i in range(1, 6)}]
        if ft06:
            suites["ft06"] = (6, ft06)
        if la:
            suites["la01_la05_transfer"] = (6, la)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = []
    for size in sizes:
        for seed in seeds:
            print(f"Training Maskable PPO on {size}x{size}, seed {seed}", flush=True)
            train_env = DummyVecEnv([lambda: GeneratedInstanceEnv(size, seed * (episodes + 256), reward_mode)])
            model = MaskablePPO(
                "MultiInputPolicy", train_env, seed=seed, verbose=0, device="cpu",
                n_steps=256, batch_size=64, gamma=1.0,
                policy_kwargs={"net_arch": [64, 64]},
            )
            model.learn(total_timesteps=episodes * size * size)
            model.save(out / f"maskable_ppo_{size}x{size}_seed{seed}")
            train_env.close()
            for suite, (train_size, instances) in suites.items():
                if train_size != size:
                    continue
                for instance in instances:
                    # The categorical action head has one output per training job.
                    if instance.num_jobs != size:
                        continue
                    result = _evaluate_policy(model, instance)
                    raw.append({"suite": suite, "method": "maskable_ppo", "seed": seed,
                                "instance": instance.name, "training_size": size,
                                "training_episodes": episodes, "reward_mode": reward_mode,
                                **result})

    # Rules are deterministic except Random, which receives each requested seed.
    for suite, (_, instances) in suites.items():
        for instance in instances:
            for name, rule in DISPATCH_RULES.items():
                rule_seeds = seeds if name == "random" else (0,)
                for seed in rule_seeds:
                    env = JobShopEnv(instance, reward_mode="dense")
                    run_episode(env, rule, seed=seed)
                    sim = env.simulator
                    raw.append({"suite": suite, "method": name, "seed": seed,
                                "instance": instance.name, "training_size": None,
                                "training_episodes": None, "reward_mode": None,
                                "makespan": sim.makespan,
                                "weighted_tardiness": sim.total_weighted_tardiness,
                                "net_revenue": sim.net_revenue})
    # Add the prior REINFORCE runs on the exact same test instances, when present.
    reinforce_path = Path(reinforce_results)
    if reinforce_path.is_file():
        prior = pd.read_csv(reinforce_path)
        included = {(suite, instance.name) for suite, (_, instances) in suites.items()
                    for instance in instances}
        for row in prior[prior["method"].astype(str).str.startswith("reinforce_")].to_dict("records"):
            if (row["suite"], row["instance"]) not in included:
                continue
            raw.append({"suite": row["suite"], "method": row["method"],
                        "seed": row["seed"], "instance": row["instance"],
                        "training_size": row.get("training_size"),
                        "training_episodes": row.get("training_updates", 0) * row.get("batch_size", 1),
                        "reward_mode": row["method"].removeprefix("reinforce_"),
                        **{metric: row[metric] for metric in
                           ("makespan", "weighted_tardiness", "net_revenue")}})

    frame = pd.DataFrame(raw)
    frame.to_csv(out / "ppo_results.csv", index=False)
    measures = ["net_revenue", "weighted_tardiness", "makespan"]
    per_run = frame.groupby(["suite", "method", "seed"])[measures].mean()
    summary = per_run.groupby(["suite", "method"]).agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(out / "ppo_comparison.csv", index=False)
    print(summary[["net_revenue_mean", "makespan_mean"]].to_string())
    print(f"Completed PPO comparison: {out / 'ppo_comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/ppo")
    parser.add_argument("--episodes", type=int, default=3200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 6])
    parser.add_argument("--test-count", type=int, default=20)
    parser.add_argument("--benchmark-dir")
    parser.add_argument("--reinforce-results", default="results/reinforce_results.csv")
    parser.add_argument("--reward-mode", choices=["dense", "sparse"], default="dense")
    run_study(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
