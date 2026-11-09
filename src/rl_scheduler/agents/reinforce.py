"""Small CPU REINFORCE experiment; run with python -m rl_scheduler.agents.reinforce."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv


FEATURE_COUNT = 10


def features(env: JobShopEnv) -> torch.Tensor:
    """One normalized feature row per job, including the objective's penalty weight.

    Shared scoring avoids a fixed job-count output layer. This is still a small
    hand-designed representation, not a complete encoding of machine intervals.
    """
    sim = env.simulator
    scale = max(1, env.instance.makespan_lower_bound())
    penalty_scale = max(1, max(j.lateness_penalty for j in env.instance.jobs))
    rows = []
    for job in env.instance.jobs:
        j = job.job_id
        op = sim.next_operation(j)
        ready = sim.job_ready_times[j]
        remaining = sim.remaining_work(j)
        start = sim.earliest_start(j) if op else ready
        rows.append([
            sim.job_progress[j] / len(job.operations), remaining / scale,
            ready / scale, (job.deadline - ready - remaining) / scale,
            (op.processing_time if op else 0) / scale, start / scale,
            (sim.machine_end_times[op.machine_id] if op else 0) / scale,
            job.lateness_penalty / penalty_scale, sim.makespan / scale,
            float(op is not None),
        ])
    return torch.tensor(rows, dtype=torch.float32)


class DispatchPolicy(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(FEATURE_COUNT, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def distribution(self, env: JobShopEnv) -> Categorical:
        mask = torch.as_tensor(env.action_masks(), dtype=torch.bool)
        if not mask.any():
            raise ValueError("Cannot choose an action in a completed episode")
        logits = self.network(features(env)).squeeze(-1)
        return Categorical(logits=logits.masked_fill(~mask, -torch.inf))


def returns_to_go(rewards: list[float]) -> torch.Tensor:
    # gamma=1 preserves the undiscounted revenue objective and dense telescoping.
    return torch.tensor(np.cumsum(rewards[::-1])[::-1].copy(), dtype=torch.float32)


def metrics(env: JobShopEnv) -> dict:
    sim = env.simulator
    return {
        "makespan": sim.makespan,
        "weighted_tardiness": sim.total_weighted_tardiness,
        "net_revenue": sim.net_revenue,
    }


def rollout(policy: DispatchPolicy, env: JobShopEnv, greedy: bool = False):
    env.reset()
    logs, entropies, rewards = [], [], []
    while not env.simulator.done:
        distribution = policy.distribution(env)
        action = distribution.probs.argmax() if greedy else distribution.sample()
        logs.append(distribution.log_prob(action))
        entropies.append(distribution.entropy())
        _, reward, _, _, _ = env.step(action.item())
        rewards.append(reward)
    return torch.stack(logs), torch.stack(entropies), rewards


def evaluate(
    policy: DispatchPolicy,
    instances: list,
    random_seed: int = 0,
    include_baselines: bool = True,
) -> list[dict]:
    """Greedy policy and all rules on exactly the same held-out instances."""
    rows = []
    with torch.no_grad():
        for instance in instances:
            env = JobShopEnv(instance, reward_mode="dense")
            rollout(policy, env, greedy=True)
            rows.append({"instance": instance.name, "method": "reinforce", **metrics(env)})
            for name, rule in (DISPATCH_RULES.items() if include_baselines else []):
                run_episode(env, rule, seed=random_seed)
                rows.append({"instance": instance.name, "method": name, **metrics(env)})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(
    *,
    updates: int = 100,
    batch_size: int = 16,
    jobs: int = 3,
    machines: int = 3,
    seed: int = 0,
    validation_seed: int = 1000000,
    validation_count: int = 20,
    reward_mode: str = "dense",
    learning_rate: float = 0.001,
    entropy_coef: float = 0.01,
    data_seed: int | None = None,
    eval_every: int = 25,
    out: str | Path = "results/reinforce",
) -> dict:
    """Train a masked policy on generated instances and save validation artifacts."""
    data_seed = seed if data_seed is None else data_seed
    if min(updates, batch_size, jobs, machines, validation_count) < 1 or batch_size < 2:
        raise ValueError("Counts must be positive and batch_size must be at least 2")
    if (
        min(seed, data_seed, validation_seed) < 0 or eval_every < 1
        or not np.isfinite(learning_rate) or learning_rate <= 0
        or not np.isfinite(entropy_coef) or entropy_coef < 0
    ):
        raise ValueError(
            "Seeds must be nonnegative and eval_every positive; learning rate "
            "must be finite and positive, entropy coefficient finite and nonnegative"
        )
    if reward_mode not in {"dense", "sparse"}:
        raise ValueError("Training reward_mode must be dense or sparse")
    if max(data_seed, validation_seed) < min(
        data_seed + updates * batch_size, validation_seed + validation_count
    ):
        raise ValueError("Training and validation seed ranges must not overlap")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    policy = DispatchPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    validation = [generate_instance(jobs, machines, validation_seed + i)
                  for i in range(validation_count)]
    initial = evaluate(policy, validation, seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(updates=updates, batch_size=batch_size, jobs=jobs, machines=machines,
                  seed=seed, data_seed=data_seed, validation_seed=validation_seed,
                  validation_count=validation_count, eval_every=eval_every,
                  reward_mode=reward_mode, learning_rate=learning_rate, entropy_coef=entropy_coef,
                  torch_version=str(torch.__version__), numpy_version=np.__version__)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    curves = []
    best_score = -float("inf")

    def validate(update):
        nonlocal best_score
        rows = evaluate(policy, validation, include_baselines=False)
        summary = {"update": update, "episodes": update * batch_size,
                   **{key: float(np.mean([r[key] for r in rows]))
                      for key in ("net_revenue", "weighted_tardiness", "makespan")}}
        curves.append(summary)
        if summary["net_revenue"] > best_score:
            best_score = summary["net_revenue"]
            torch.save({"state_dict": policy.state_dict(), "hidden_size": 64,
                        "config": config, "update": update}, out / "best_policy.pt")
        write_csv(out / "validation_curve.csv", curves)

    validate(0)
    history = []
    for update in range(updates):
        batch = []
        for i in range(batch_size):
            instance = generate_instance(jobs, machines, data_seed + update * batch_size + i)
            env = JobShopEnv(instance, reward_mode=reward_mode)
            logs, entropies, rewards = rollout(policy, env)
            # Instance-dependent scaling is fixed before any actions are taken.
            scale = max(1, sum(j.revenue for j in instance.jobs))
            batch.append((logs, entropies, returns_to_go(rewards) / scale, metrics(env)))
        targets = torch.stack([item[2] for item in batch])
        # Other independent episodes provide a per-decision baseline, avoiding
        # the bias from subtracting an episode's own sampled return.
        baseline = (targets.sum(dim=0, keepdim=True) - targets) / (batch_size - 1)
        losses = [-(logs * (targets[i] - baseline[i])).sum() - entropy_coef * entropy.mean()
                  for i, (logs, entropy, _, _) in enumerate(batch)]
        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"update": update + 1, "loss": loss.item(),
                        "gradient_norm": grad_norm.item(),
                        "mean_entropy": float(torch.stack([b[1].detach().mean() for b in batch]).mean()),
                        "mean_net_revenue": np.mean([b[3]["net_revenue"] for b in batch]),
                        "mean_weighted_tardiness": np.mean([b[3]["weighted_tardiness"] for b in batch])})
        if (update + 1) % eval_every == 0 or update + 1 == updates:
            validate(update + 1)
            write_csv(out / "training.csv", history)
    final = evaluate(policy, validation, seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "hidden_size": 64, "config": config}, out / "policy.pt")
    write_csv(out / "training.csv", history)
    write_csv(out / "validation_initial.csv", initial)
    write_csv(out / "validation.csv", final)
    return {method: float(np.mean([r["net_revenue"] for r in final if r["method"] == method]))
            for method in ("reinforce", *DISPATCH_RULES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [("updates", 100), ("batch-size", 16), ("jobs", 3),
                          ("machines", 3), ("seed", 0), ("validation-seed", 1000000),
                          ("validation-count", 20), ("eval-every", 25)]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--reward-mode", choices=["dense", "sparse"], default="dense")
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--out", default="results/reinforce")
    print(json.dumps(train(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
