"""Compare masked A2C, masked Double DQN, and cross-entropy policy search.

Run with ``python -m rl_scheduler.agents.learning_suite`` after installing
``pip install -e '.[rl]'``.
"""

from __future__ import annotations

import argparse
import random
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical

from rl_scheduler.agents.reinforce import features
from rl_scheduler.baselines.dispatch_rules import DELAY_RULES, DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv


FEATURES = 10
# Indices follow reinforce.features. Slack includes remaining work, so the
# processing ablation removes slack as well as the two direct duration inputs.
CEM_EXCLUDED = {
    "cem": (),
    "cem_no_penalty": (7,),
    "cem_no_slack": (3,),
    "cem_no_processing": (1, 3, 4),
}
CEM_POPULATION = 24
CEM_ELITE_COUNT = 5
CEM_INSTANCES_PER_GENERATION = 4


class ActorCritic(nn.Module):
    """Shared per-job actor with a pooled state-value critic."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(FEATURES, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(FEATURES * 2, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, job_features: torch.Tensor):
        logits = self.actor(job_features).squeeze(-1)
        pooled = torch.cat((job_features.mean(dim=0), job_features.max(dim=0).values))
        return logits, self.critic(pooled).squeeze(-1)


class JobQNetwork(nn.Module):
    """Shared Q scorer, yielding one action value per job without a fixed output head."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, job_features: torch.Tensor) -> torch.Tensor:
        return self.net(job_features).squeeze(-1)


class A2CAgent:
    def __init__(self, model: ActorCritic):
        self.model = model

    def act(self, env: JobShopEnv, greedy: bool = True) -> int:
        state = features(env)
        mask = torch.as_tensor(env.action_masks(), dtype=torch.bool)
        with torch.no_grad():
            logits, _ = self.model(state)
            distribution = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
            action = distribution.probs.argmax() if greedy else distribution.sample()
        return int(action.item())


class DQNAgent:
    def __init__(self, model: JobQNetwork):
        self.model = model

    def act(self, env: JobShopEnv, greedy: bool = True) -> int:
        state = features(env)
        mask = torch.as_tensor(env.action_masks(), dtype=torch.bool)
        with torch.no_grad():
            q_values = self.model(state).masked_fill(~mask, -torch.inf)
        if greedy:
            return int(q_values.argmax().item())
        return int(Categorical(logits=q_values).sample().item())


class LinearAgent:
    def __init__(self, weights: np.ndarray):
        self.weights = np.asarray(weights, dtype=np.float32)

    def act(self, env: JobShopEnv, greedy: bool = True) -> int:
        scores = features(env).numpy() @ self.weights
        scores[~env.action_masks()] = -np.inf
        return int(np.argmax(scores))


def _scaled_returns(rewards: list[float], scale: float) -> torch.Tensor:
    return torch.tensor(np.cumsum(rewards[::-1])[::-1].copy(), dtype=torch.float32) / scale


def train_a2c(
    *, size: int, episodes: int, seed: int, data_seed: int,
    reward_mode: str = "dense", learning_rate: float = 0.001, entropy_coef: float = 0.01,
) -> A2CAgent:
    """Train episodic advantage actor-critic with masked categorical actions."""
    torch.manual_seed(seed)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for episode in range(episodes):
        instance = generate_instance(size, size, data_seed + episode)
        env = JobShopEnv(instance, reward_mode=reward_mode)
        log_probs, values, entropies, rewards = [], [], [], []
        while not env.simulator.done:
            state = features(env)
            mask = torch.as_tensor(env.action_masks(), dtype=torch.bool)
            logits, value = model(state)
            distribution = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
            action = distribution.sample()
            _, reward, _, _, _ = env.step(action.item())
            log_probs.append(distribution.log_prob(action))
            entropies.append(distribution.entropy())
            values.append(value)
            rewards.append(reward)
        scale = max(1.0, sum(job.revenue for job in instance.jobs))
        targets = _scaled_returns(rewards, scale)
        values_t = torch.stack(values)
        advantage = targets - values_t
        actor_loss = -(torch.stack(log_probs) * advantage.detach()).mean()
        critic_loss = torch.nn.functional.smooth_l1_loss(values_t, targets)
        entropy = torch.stack(entropies).mean()
        loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return A2CAgent(model)


def _dqn_update(
    online: JobQNetwork, target: JobQNetwork, optimizer, batch: list[tuple],
) -> None:
    states = torch.as_tensor(np.stack([x[0] for x in batch]), dtype=torch.float32)
    actions = torch.as_tensor([x[2] for x in batch], dtype=torch.long)
    rewards = torch.as_tensor([x[3] for x in batch], dtype=torch.float32)
    next_states = torch.as_tensor(np.stack([x[4] for x in batch]), dtype=torch.float32)
    next_masks = torch.as_tensor(np.stack([x[5] for x in batch]), dtype=torch.bool)
    done = torch.as_tensor([x[6] for x in batch], dtype=torch.bool)
    current = online(states).gather(1, actions[:, None]).squeeze(1)
    next_values = torch.zeros_like(rewards)
    active = ~done
    if active.any():
        active_states, active_masks = next_states[active], next_masks[active]
        online_q = online(active_states).masked_fill(~active_masks, -torch.inf)
        next_actions = online_q.argmax(dim=1)
        with torch.no_grad():
            next_values[active] = target(active_states).gather(1, next_actions[:, None]).squeeze(1)
    expected = rewards + next_values
    loss = nn.functional.smooth_l1_loss(current, expected.detach())
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), 1.0)
    optimizer.step()
    with torch.no_grad():
        for target_param, online_param in zip(target.parameters(), online.parameters()):
            target_param.lerp_(online_param, 0.01)


def train_dqn(
    *, size: int, episodes: int, seed: int, data_seed: int,
    reward_mode: str = "dense", batch_size: int = 64, replay_capacity: int = 20000,
) -> DQNAgent:
    """Train masked Double DQN with replay, target network, and epsilon exploration."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    online, target = JobQNetwork(), JobQNetwork()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.0005)
    replay: deque[tuple] = deque(maxlen=replay_capacity)
    total_steps = max(1, episodes * size * size)
    steps = updates = 0
    for episode in range(episodes):
        instance = generate_instance(size, size, data_seed + episode)
        env = JobShopEnv(instance, reward_mode=reward_mode)
        env.reset()
        scale = max(1.0, sum(job.revenue for job in instance.jobs))
        while not env.simulator.done:
            state = features(env).numpy()
            mask = env.action_masks()
            epsilon = max(0.05, 1.0 - 0.95 * steps / total_steps)
            if rng.random() < epsilon:
                action = rng.choice(np.flatnonzero(mask).tolist())
            else:
                action = DQNAgent(online).act(env)
            _, reward, done, _, _ = env.step(action)
            next_state = features(env).numpy()
            next_mask = env.action_masks()
            replay.append((state, mask, action, reward / scale, next_state, next_mask, done))
            steps += 1
            if len(replay) >= max(batch_size, 256) and steps % 4 == 0:
                _dqn_update(online, target, optimizer, rng.sample(list(replay), batch_size))
                updates += 1
        if updates == 0 and len(replay) >= batch_size:
            _dqn_update(online, target, optimizer, rng.sample(list(replay), batch_size))
            updates += 1
    online.eval()
    return DQNAgent(online)


def _linear_return(instance, weights: np.ndarray, reward_mode: str = "dense") -> float:
    env = JobShopEnv(instance, reward_mode=reward_mode)
    env.reset()
    while not env.simulator.done:
        scores = features(env).numpy() @ weights
        scores[~env.action_masks()] = -np.inf
        env.step(int(np.argmax(scores)))
    scale = max(1.0, sum(job.revenue for job in instance.jobs))
    return env.simulator.net_revenue / scale


def train_cem(
    *, size: int, episodes: int, seed: int, data_seed: int,
    population: int = CEM_POPULATION, elite_count: int = CEM_ELITE_COUNT,
    instances_per_generation: int = CEM_INSTANCES_PER_GENERATION,
    excluded: tuple[int, ...] = (),
    reward_mode: str = "dense",
) -> LinearAgent:
    """Learn a linear dispatch policy with the cross-entropy method (CEM)."""
    if population < 2 or not 1 <= elite_count < population or instances_per_generation < 1:
        raise ValueError("CEM needs population >= 2, 1 <= elite_count < population, and instances >= 1")
    rng = np.random.default_rng(seed)
    generations = max(1, episodes // (population * instances_per_generation))
    mean, std = np.zeros(FEATURES, dtype=np.float32), np.ones(FEATURES, dtype=np.float32)
    for generation in range(generations):
        training_instances = [generate_instance(size, size,
            data_seed + generation * instances_per_generation + i)
            for i in range(instances_per_generation)]
        candidates = rng.normal(mean, std, size=(population, FEATURES)).astype(np.float32)
        candidates[:, excluded] = 0.0
        scores = np.asarray([np.mean([_linear_return(instance, weights, reward_mode)
                                      for instance in training_instances])
                             for weights in candidates])
        elites = candidates[np.argsort(scores)[-elite_count:]]
        mean = 0.2 * mean + 0.8 * elites.mean(axis=0)
        std = np.maximum(0.05, 0.2 * std + 0.8 * elites.std(axis=0))
    return LinearAgent(mean)


def _evaluate(agent, instance) -> dict:
    env = JobShopEnv(instance, reward_mode="dense")
    env.reset()
    while not env.simulator.done:
        env.step(agent.act(env))
    sim = env.simulator
    return {"makespan": sim.makespan, "weighted_tardiness": sim.total_weighted_tardiness,
            "net_revenue": sim.net_revenue}


def run_study(
    *, out: str | Path = "results/learning_suite", episodes: int = 1000,
    seeds: tuple[int, ...] = (0, 1, 2), sizes: tuple[int, ...] = (3, 6),
    eval_sizes: tuple[str, ...] = ("3x3", "6x6", "10x5", "10x10"),
    test_count: int = 20, algorithms: tuple[str, ...] = ("a2c", "dqn", "cem"),
    reward_mode: str = "dense", reinforce_results: str | Path = "results/reinforce_results.csv",
    ppo_results: str | Path = "results/ppo/ppo_results.csv",
) -> None:
    """Train learning protocols and compare on shared held-out instances."""
    known = {"a2c", "dqn", *CEM_EXCLUDED}
    if (not algorithms or set(algorithms) - known or not seeds or min(seeds) < 0
            or not sizes or min(sizes) < 1 or min(episodes, test_count) < 1
            or reward_mode not in {"dense", "sparse"}):
        raise ValueError("Choose a2c/dqn/cem and positive counts, seeds, sizes, and reward mode")
    torch.set_num_threads(1)
    dimensions = []
    for value in eval_sizes:
        try:
            jobs, machines = (int(part) for part in value.lower().split("x", maxsplit=1))
        except (ValueError, TypeError):
            raise ValueError(f"Invalid evaluation size {value!r}; use JOBSxMACHINES") from None
        if jobs < 1 or machines < 1:
            raise ValueError(f"Evaluation dimensions must be positive: {value}")
        if (jobs, machines) not in dimensions:
            dimensions.append((jobs, machines))
    if not dimensions:
        raise ValueError("At least one evaluation size is required")

    benchmarks = [b["instance"] for b in load_benchmark_instances()
                  if b["name"] != "taillard_demo"]
    suites: dict[str, tuple[tuple[int, int], list]] = {}
    for jobs, machines in dimensions:
        suites[f"generated_{jobs}x{machines}"] = (
            (jobs, machines),
            [generate_instance(jobs, machines, 2000000 + i) for i in range(test_count)],
        )
    if (3, 3) in dimensions:
        small = [b for b in benchmarks if b.num_jobs == 3 and b.num_machines == 3]
        if small:
            suites["small_benchmarks"] = ((3, 3), small)
    if (6, 6) in dimensions:
        ft06 = [b for b in benchmarks if b.name == "ft06"]
        if ft06:
            suites["ft06"] = ((6, 6), ft06)
    if (10, 5) in dimensions:
        la = [b for b in benchmarks if b.name in {f"la0{i}" for i in range(1, 6)}]
        if la:
            suites["la01_la05_transfer"] = ((10, 5), la)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    trainers = {"a2c": train_a2c, "dqn": train_dqn}
    trainers.update({name: partial(train_cem, excluded=indices)
                     for name, indices in CEM_EXCLUDED.items()})
    for size in sizes:
        for algorithm in algorithms:
            for seed in seeds:
                print(f"Training {algorithm.upper()} on {size}x{size}, seed {seed}", flush=True)
                data_seed = seed * (episodes + 1)
                checkpoint = out / f"{algorithm}_{size}x{size}_seed{seed}.pt"
                config = {"algorithm": algorithm, "size": size, "episodes": episodes,
                          "seed": seed, "data_seed": data_seed, "reward_mode": reward_mode}
                agent = None
                if checkpoint.is_file():
                    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    saved_config = saved.get("config") if isinstance(saved, dict) else None
                    # The first interrupted default run saved bare A2C/DQN state dicts.
                    legacy_default = (saved_config is None and size == 3 and episodes == 1000
                                      and reward_mode == "dense" and algorithm in {"a2c", "dqn"})
                    if saved_config == config or legacy_default:
                        print(f"Loading existing checkpoint {checkpoint}", flush=True)
                        if algorithm in CEM_EXCLUDED:
                            agent = LinearAgent(np.asarray(saved["weights"], dtype=np.float32))
                        elif algorithm == "a2c":
                            model = ActorCritic()
                            model.load_state_dict(saved.get("state_dict", saved))
                            agent = A2CAgent(model.eval())
                        else:
                            model = JobQNetwork()
                            model.load_state_dict(saved.get("state_dict", saved))
                            agent = DQNAgent(model.eval())
                if agent is None:
                    agent = trainers[algorithm](size=size, episodes=episodes, seed=seed,
                                                data_seed=data_seed, reward_mode=reward_mode)
                    if algorithm in CEM_EXCLUDED:
                        payload = {"weights": agent.weights.tolist(), "config": config}
                    else:
                        payload = {"state_dict": agent.model.state_dict(), "config": config}
                    torch.save(payload, checkpoint)
                for suite, (_, instances) in suites.items():
                    for instance in instances:
                        result = _evaluate(agent, instance)
                        method_episodes = episodes
                        if algorithm in CEM_EXCLUDED:
                            batch = CEM_POPULATION * CEM_INSTANCES_PER_GENERATION
                            method_episodes = max(1, episodes // batch) * batch
                        rows.append({"suite": suite, "method": algorithm, "seed": seed,
                                     "instance": instance.name, "training_size": size,
                                     "test_jobs": instance.num_jobs,
                                     "test_machines": instance.num_machines,
                                     "training_episodes": method_episodes,
                                     "reward_mode": reward_mode, **result})

    for suite, (_, instances) in suites.items():
        for instance in instances:
            for name, rule in (DISPATCH_RULES | DELAY_RULES).items():
                for seed in (seeds if name == "random" else (0,)):
                    env = JobShopEnv(instance, reward_mode="dense")
                    run_episode(env, rule, seed=seed)
                    sim = env.simulator
                    rows.append({"suite": suite, "method": name, "seed": seed,
                                 "instance": instance.name, "training_size": None,
                                 "test_jobs": instance.num_jobs,
                                 "test_machines": instance.num_machines,
                                 "training_episodes": None, "reward_mode": None,
                                 "makespan": sim.makespan,
                                 "weighted_tardiness": sim.total_weighted_tardiness,
                                 "net_revenue": sim.net_revenue})

    included = {(suite, instance.name): (instance.num_jobs, instance.num_machines)
                for suite, (_, instances) in suites.items() for instance in instances}
    for path, methods in ((Path(reinforce_results), {"reinforce_dense", "reinforce_sparse"}),
                          (Path(ppo_results), {"maskable_ppo"})):
        if not path.is_file():
            continue
        prior = pd.read_csv(path)
        for row in prior[prior["method"].isin(methods)].to_dict("records"):
            key = (row["suite"], row["instance"])
            if key in included:
                test_jobs, test_machines = included[key]
                rows.append({"suite": row["suite"], "method": row["method"],
                             "seed": row["seed"], "instance": row["instance"],
                             "training_size": row.get("training_size"),
                             "test_jobs": test_jobs, "test_machines": test_machines,
                             "training_episodes": row.get("training_updates", 0)
                                 * row.get("batch_size", 1),
                             "reward_mode": row["method"].removeprefix("reinforce_")
                                 if row["method"].startswith("reinforce_") else row.get("reward_mode"),
                             **{metric: row[metric] for metric in
                                ("makespan", "weighted_tardiness", "net_revenue")}})

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "learning_results.csv", index=False)
    if "cem" in algorithms and len(set(algorithms) & CEM_EXCLUDED.keys()) > 1:
        # Each difference compares the same instance, training size and policy seed.
        keys = ["suite", "instance", "training_size", "seed"]
        paired = frame[frame.method.isin(CEM_EXCLUDED)].pivot(
            index=keys, columns="method", values="net_revenue")
        deltas = paired.drop(columns="cem").rsub(paired["cem"], axis="index")
        weighted = frame[frame.method == "weighted_delay"].set_index(["suite", "instance"])
        baseline = weighted.net_revenue.reindex(paired.index.droplevel(["training_size", "seed"]))
        deltas["weighted_delay"] = paired["cem"] - baseline.to_numpy()
        deltas.to_csv(out / "cem_revenue_differences.csv")
    per_run = frame.groupby(["suite", "method", "training_size", "seed"], dropna=False)[
        ["net_revenue", "weighted_tardiness", "makespan"]].mean()
    summary = per_run.groupby(["suite", "method", "training_size"], dropna=False).agg(
        ["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(out / "learning_comparison.csv", index=False)
    print(summary[["net_revenue_mean", "makespan_mean"]].to_string())
    print(f"Saved learning comparison in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/learning_suite")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 6],
                        help="square instance sizes used for training")
    parser.add_argument("--eval-sizes", nargs="+", default=["3x3", "6x6", "10x5", "10x10"],
                        help="test dimensions as JOBSxMACHINES; policies are evaluated across sizes")
    parser.add_argument("--test-count", type=int, default=20)
    parser.add_argument("--algorithms", nargs="+", choices=["a2c", "dqn", *CEM_EXCLUDED],
                        default=["a2c", "dqn", "cem"])
    parser.add_argument("--reward-mode", choices=["dense", "sparse"], default="dense")
    parser.add_argument("--reinforce-results", default="results/reinforce_results.csv")
    parser.add_argument("--ppo-results", default="results/ppo/ppo_results.csv")
    run_study(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
