"""Create four figures from recorded experiments; never train or modify input CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = {
    "random": "Random", "spt": "SPT", "edd": "EDD", "mwkr": "MWKR", "fifo": "FIFO",
    "reinforce_dense": "REINFORCE · dense", "reinforce_sparse": "REINFORCE · sparse",
    "maskable_ppo": "Maskable PPO", "a2c": "A2C", "dqn": "Double DQN", "cem": "CEM",
}
COLORS = {method: "#89939e" for method in LABELS}
COLORS.update(reinforce_dense="#2463a6", reinforce_sparse="#d87826",
              maskable_ppo="#36877b", a2c="#36877b", dqn="#36877b", cem="#36877b")


def common_method_scores(frame: pd.DataFrame, suite: str, size: int) -> pd.DataFrame:
    """Same-size models, identical instances; average within seed before reporting SD."""
    selected = frame[(frame.suite == suite) &
                     (frame.training_size.isna() | (frame.training_size == size))].copy()
    expected = None
    for method in LABELS:
        group = selected[selected.method == method]
        if group.empty:
            raise ValueError(f"Missing {method} on {suite}")
        for _, run in group.groupby('seed'):
            names = set(run.instance)
            if run.instance.duplicated().any():
                raise ValueError(f"Duplicate results for {method} on {suite}")
            if expected is None:
                expected = names
            if names != expected:
                raise ValueError(f"Different test instances for {method} on {suite}")
    means = selected.groupby(["method", "seed"]).net_revenue.mean()
    return means.groupby("method").agg(["mean", "std"]).reindex(LABELS)


def heuristic_advantage(frame: pd.DataFrame) -> pd.DataFrame:
    """Revenue difference scaled by constant job value, safe for negative net revenue."""
    keys = ["suite", "instance"]
    rules = frame[frame.method.isin(["random", "spt", "edd", "mwkr", "fifo"])]
    # Average Random's seeds first; do not choose its luckiest sample.
    rule_means = rules.groupby(keys + ["method"]).net_revenue.mean()
    best = rule_means.groupby(keys).max().rename("best_rule_revenue")
    learned = frame[frame.method.str.startswith("reinforce_")].merge(best, on=keys, how="left")
    if learned.best_rule_revenue.isna().any() or (learned.gross_revenue <= 0).any():
        raise ValueError("Every learned result needs heuristic references and positive gross revenue")
    learned["advantage"] = 100 * (learned.net_revenue - learned.best_rule_revenue) / learned.gross_revenue
    return learned


def save(fig, path: Path, footer: str):
    fig.text(0.02, 0.015, footer, fontsize=9, color="#444444", va="bottom")
    fig.tight_layout(rect=(0, 0.09, 1, 0.87 if fig.legends else 0.94))
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def plot_results(results: str | Path = "results", out: str | Path | None = None):
    results = Path(results)
    out = Path(out) if out else results
    curves = pd.read_csv(results / "training_progress.csv")
    transfer = pd.read_csv(results / "generalization_results.csv")
    learning = pd.read_csv(results / "learning_suite" / "learning_results.csv")
    expected = {(size, mode, seed) for size in (3, 6)
                for mode in ("dense", "sparse") for seed in (0, 1, 2)}
    runs = curves.groupby(["training_size", "reward_mode", "seed"])
    if set(runs.groups) != expected or not (runs['update'].max() == 200).all():
        raise ValueError("Figures require the completed default study: 12 runs of 200 updates")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, size in zip(axes, (3, 6)):
        for mode in ("dense", "sparse"):
            data = curves[(curves.training_size == size) & (curves.reward_mode == mode)]
            grouped = data.groupby("episodes").net_revenue
            mean, std = grouped.mean(), grouped.std().fillna(0)
            color = COLORS[f"reinforce_{mode}"]
            ax.plot(mean.index, mean, label=mode.capitalize(), color=color, linewidth=2)
            ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.14)
        ax.set(title=f"Train on {size} × {size}", xlabel="Training episodes", ylabel="Validation net revenue")
        ax.grid(alpha=0.15)
        ax.legend(frameon=False)
    fig.suptitle("Does training help, and does dense reward learn faster?", fontsize=15)
    save(fig, out / "reward_learning.png",
         "Fixed 30-instance validation sets. Lines: mean of 3 seeds; shading: ±1 seed SD. Higher is better.\n"
         "Validation selects checkpoints; these curves are not test results.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8))
    for ax, size in zip(axes, (3, 6)):
        scores = common_method_scores(learning, f"generated_{size}x{size}", size)
        y = np.arange(len(scores))
        ax.barh(y, scores['mean'], xerr=scores['std'].fillna(0), capsize=3,
                color=[COLORS[m] for m in scores.index])
        ax.set_yticks(y, [LABELS[m] for m in scores.index])
        ax.invert_yaxis()
        ax.axvline(0, color="#444444", linewidth=0.7)
        ax.set(title=f"{size} × {size} test shops", xlabel="Mean net revenue (higher is better)")
        ax.grid(axis='x', alpha=0.15)
    fig.suptitle("How do the learned policies compare with dispatch rules?", fontsize=15)
    save(fig, out / "method_comparison.png",
         "Same 20 test instances per panel. Error bars: SD of 3 seed means; deterministic rules have no error bars.\n"
         "Budgets differ: REINFORCE/PPO ≈3,200 episodes; A2C/DQN 1,000; CEM 960. Descriptive, not an equal-compute ranking.")

    advantage = heuristic_advantage(transfer)
    panels = [(["generated_3x3", "generated_6x6", "generated_10x5", "generated_10x10"],
               ["3×3", "6×6", "10×5", "10×10"], "Fresh generated shops"),
              (["ft06", "la01_la05", "ta01_ta05", "ta11_ta15"],
               ["ft06\n6×6", "la01–05\n10×5", "ta01–05\n15×15", "ta11–15\n20×15"], "Published benchmarks")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (suites, labels, title) in zip(axes, panels):
        for size in (3, 6):
            for mode in ("dense", "sparse"):
                data = advantage[(advantage.training_size == size) &
                                 (advantage.method == f"reinforce_{mode}")]
                runs = data.groupby(["suite", "seed"]).advantage.mean()
                mean = runs.groupby('suite').mean().reindex(suites)
                std = runs.groupby('suite').std().reindex(suites).fillna(0)
                ax.errorbar(range(4), mean, yerr=std, marker='o', capsize=3,
                            linestyle='--' if size == 3 else '-', color=COLORS[f"reinforce_{mode}"],
                            label=f"Train {size}×{size}, {mode}")
        ax.axhline(0, color="#444444", linewidth=1)
        ax.set_xticks(range(4), labels)
        ax.set(title=title, ylabel="Revenue advantage / total job value (%)", xlabel="Test size")
        ax.grid(axis='y', alpha=0.15)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Do small-trained policies transfer without retraining?", fontsize=15)
    save(fig, out / "size_generalization.png",
         "Zero = best heuristic chosen separately for each instance (Random averaged first). Above zero is better.\n"
         "Error bars: ±1 SD across training seeds. Generated tests use fresh seeds 3,000,000 onward; benchmark groups have 1 or 5 instances.")

    methods = ["random", "spt", "edd", "mwkr", "fifo", "reinforce_dense", "reinforce_sparse"]
    colors = ["#8b8b8b", "#8f63a6", "#b99b32", "#36877b", "#242424", "#2463a6", "#d87826"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, suite, title in zip(axes.flat, panels[1][0], panels[1][1]):
        data = transfer[(transfer.suite == suite) &
                        (transfer.training_size.isna() | (transfer.training_size == 6))].copy()
        data['retained_revenue'] = 100 * data.net_revenue / data.gross_revenue
        for method, color in zip(methods, colors):
            group = data[data.method == method]
            ax.scatter(group.published_gap_percent.mean(), group.retained_revenue.mean(),
                       color=color, s=85, marker='D' if method.startswith('reinforce') else 'o',
                       label=LABELS[method], edgecolors='white', linewidth=0.5)
        refs = data.drop_duplicates('instance')
        available = refs.revenue_reference.notna()
        if available.all():
            revenue = 100 * refs.loc[available, 'revenue_reference'] / refs.loc[available, 'gross_revenue']
            ax.axhline(revenue.mean(), color='#777777', linestyle=':', linewidth=1.3)
        proved = int(refs.revenue_optimal_scaled.sum())
        ax.set(title=f"{title.replace(chr(10), ' · ')}   (WT proved: {proved}/{len(refs)})",
               xlabel="Makespan gap to published best (%) — lower is better",
               ylabel="Net revenue / total job value (%)")
        ax.grid(alpha=0.15)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Revenue and makespan reward different schedules", fontsize=15)
    save(fig, out / "revenue_makespan.png",
         "Upper-left is better. Points average instances and seeds; REINFORCE trained on 6×6 only.\n"
         "Dotted line: 2-second CP-SAT revenue incumbents, shown only for complete groups. WT proofs use rounded penalty weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results')
    parser.add_argument('--out')
    args = parser.parse_args()
    plot_results(args.results, args.out)


if __name__ == '__main__':
    main()
