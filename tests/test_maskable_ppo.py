"""Tests for the Maskable PPO training adapter, evaluation and study runner."""

import builtins
import shutil

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from conftest import BENCHMARK_DIR, assert_feasible_schedule
from rl_scheduler.agents import maskable_ppo as ppo_module
from rl_scheduler.agents.maskable_ppo import GeneratedInstanceEnv, _evaluate_policy, run_study
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv


def _routing(instance):
    return [[(op.machine_id, op.processing_time) for op in job.operations] for job in instance.jobs]


# --- Training adapter (no stable-baselines3 needed) ---------------------------


def test_adapter_draws_consecutive_generated_instances_each_episode():
    env = GeneratedInstanceEnv(size=3, data_seed=40, reward_mode="dense")
    names = []
    for _ in range(3):
        env.reset()
        names.append(env.env.instance.name)
    assert names == ["gen_3x3_40", "gen_3x3_41", "gen_3x3_42"]
    assert _routing(env.env.instance) == _routing(generate_instance(3, 3, 42))


def test_adapter_keeps_fixed_spaces_and_passes_reward_mode_through():
    env = GeneratedInstanceEnv(size=4, data_seed=0, reward_mode="sparse")
    spaces = (env.observation_space, env.action_space)
    obs, _ = env.reset(seed=1)
    assert (env.observation_space, env.action_space) == spaces
    assert env.observation_space.contains(obs)
    assert env.env.simulator.reward_mode == "sparse"


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_adapter_episode_return_is_net_revenue_and_mask_tracks_progress(mode):
    env = GeneratedInstanceEnv(size=3, data_seed=7, reward_mode=mode)
    obs, _ = env.reset()
    total, terminated = 0.0, False
    while not terminated:
        mask = env.action_masks()
        np.testing.assert_array_equal(mask, obs["valid_action_mask"].astype(bool))
        action = int(np.flatnonzero(mask)[-1])
        obs, reward, terminated, truncated, info = env.step(action)
        assert not truncated
        total += reward
    assert not env.action_masks().any()
    assert total == pytest.approx(info["net_revenue"])
    assert_feasible_schedule(env.env.simulator)


def test_adapter_instance_follows_the_episode_counter_not_the_reset_seed():
    """By design every training episode gets a fresh instance, even if SB3 re-seeds.

    This is why the adapter (unlike JobShopEnv) does not pass Gymnasium's
    same-seed determinism check.
    """
    env = GeneratedInstanceEnv(size=2, data_seed=0, reward_mode="dense")
    env.reset(seed=5)
    first = env.env.instance.name
    env.reset(seed=5)
    assert (first, env.env.instance.name) == ("gen_2x2_0", "gen_2x2_1")


def test_each_adapter_episode_passes_the_gymnasium_checker():
    import warnings

    env = GeneratedInstanceEnv(size=2, data_seed=0, reward_mode="dense")
    env.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        check_env(env.env, skip_render_check=True)


# --- Policy evaluation with a stand-in model ------------------------------------


class _RecordingModel:
    """Implements the ``predict`` interface MaskablePPO exposes; picks the last valid job."""

    def __init__(self):
        self.calls = []

    def predict(self, obs, action_masks=None, deterministic=False):
        self.calls.append((obs["valid_action_mask"].copy(), action_masks.copy(), deterministic))
        return np.int64(np.flatnonzero(action_masks)[-1]), None


def test_evaluate_policy_uses_masks_deterministically_and_reports_metrics():
    instance = generate_instance(4, 3, 21)
    model = _RecordingModel()
    result = _evaluate_policy(model, instance)

    assert len(model.calls) == sum(len(job.operations) for job in instance.jobs)
    for obs_mask, passed_mask, deterministic in model.calls:
        assert deterministic is True
        np.testing.assert_array_equal(passed_mask, obs_mask.astype(bool))

    reference = JobShopEnv(instance, reward_mode="dense")
    reference.reset()
    while not reference.simulator.done:
        reference.step(int(np.flatnonzero(reference.action_masks())[-1]))
    sim = reference.simulator
    assert result == {"makespan": sim.makespan,
                      "weighted_tardiness": sim.total_weighted_tardiness,
                      "net_revenue": sim.net_revenue}


def test_missing_optional_dependencies_give_an_install_hint(monkeypatch, tmp_path):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith(("sb3_contrib", "stable_baselines3")):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(RuntimeError, match=r"\[ppo\]"):
        run_study(out=tmp_path / "ppo")
    assert not (tmp_path / "ppo").exists()


# --- Study runner (needs the optional [ppo] extra) ------------------------------

try:
    import sb3_contrib  # noqa: F401
    HAVE_SB3 = True
except ImportError:
    HAVE_SB3 = False
needs_sb3 = pytest.mark.skipif(not HAVE_SB3, reason="install the optional [ppo] extra")

TINY = dict(episodes=2, seeds=(0,), sizes=(2,), test_count=2)


def _study(tmp_path, **overrides):
    out = tmp_path / "ppo"
    run_study(**{**TINY, "out": out, "reinforce_results": tmp_path / "missing.csv", **overrides})
    return out


@needs_sb3
@pytest.mark.parametrize("override", [
    {"seeds": ()}, {"seeds": (0, 0)}, {"seeds": (-1,)}, {"sizes": ()}, {"sizes": (2, 2)},
    {"sizes": (0,)}, {"episodes": 0}, {"test_count": 0}, {"reward_mode": "legacy"},
])
def test_study_rejects_invalid_configuration_before_writing(override, tmp_path):
    with pytest.raises(ValueError):
        _study(tmp_path, **override)
    assert not (tmp_path / "ppo").exists()


@needs_sb3
def test_study_rejects_a_missing_benchmark_directory(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        _study(tmp_path, benchmark_dir=tmp_path / "nope")
    assert not (tmp_path / "ppo").exists()


@needs_sb3
def test_study_rejects_an_empty_benchmark_directory(tmp_path):
    """The loader falls back to the demo instance; an explicit directory must not."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No usable"):
        _study(tmp_path, benchmark_dir=empty)
    assert not (tmp_path / "ppo").exists()


@needs_sb3
def test_study_rejects_a_directory_with_only_unparseable_files(tmp_path):
    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "notes.txt").write_text("not a schedule\n")
    with pytest.warns(UserWarning, match="notes.txt"):
        with pytest.raises(ValueError, match="No usable"):
            _study(tmp_path, benchmark_dir=junk)


@needs_sb3
def test_study_rejects_a_directory_with_only_the_duplicate_demo(tmp_path):
    only_duplicate = tmp_path / "dup"
    only_duplicate.mkdir()
    shutil.copy(BENCHMARK_DIR / "taillard_demo.txt", only_duplicate)
    with pytest.raises(ValueError, match="No usable"):
        _study(tmp_path, benchmark_dir=only_duplicate)


@needs_sb3
def test_study_trains_saves_and_compares_against_rules(tmp_path):
    out = _study(tmp_path, seeds=(0, 1))
    results = pd.read_csv(out / "ppo_results.csv")
    assert set(results.method) == {"maskable_ppo", "random", "spt", "edd", "mwkr", "fifo"}
    assert set(results.instance) == {"gen_2x2_2000000", "gen_2x2_2000001"}
    counts = results.groupby("method").size()
    assert counts["maskable_ppo"] == 4 and counts["random"] == 4 and counts["spt"] == 2
    ppo = results[results.method == "maskable_ppo"]
    assert (ppo.training_size == 2).all() and (ppo.training_episodes == 2).all()
    assert (ppo.reward_mode == "dense").all()
    for _, row in results.iterrows():
        instance = generate_instance(2, 2, int(row.instance.rsplit("_", 1)[1]))
        assert row.net_revenue + row.weighted_tardiness == pytest.approx(
            sum(job.revenue for job in instance.jobs))
    assert {p.name for p in out.glob("*.zip")} == {
        "maskable_ppo_2x2_seed0.zip", "maskable_ppo_2x2_seed1.zip"}

    summary = pd.read_csv(out / "ppo_comparison.csv")
    row = summary[summary.method == "maskable_ppo"].iloc[0]
    per_seed = ppo.groupby("seed").net_revenue.mean()
    assert row.net_revenue_mean == pytest.approx(per_seed.mean())
    assert row.net_revenue_count == 2


@needs_sb3
def test_saved_model_reproduces_recorded_evaluation(tmp_path):
    from sb3_contrib import MaskablePPO

    out = _study(tmp_path)
    model = MaskablePPO.load(out / "maskable_ppo_2x2_seed0", device="cpu")
    results = pd.read_csv(out / "ppo_results.csv")
    for _, row in results[results.method == "maskable_ppo"].iterrows():
        instance = generate_instance(2, 2, int(row.instance.rsplit("_", 1)[1]))
        assert _evaluate_policy(model, instance)["net_revenue"] == pytest.approx(row.net_revenue)


@needs_sb3
def test_ppo_is_only_evaluated_on_instances_matching_its_action_head(tmp_path):
    data = tmp_path / "benchmarks"
    data.mkdir()
    for name in ("ft06", "la01"):
        shutil.copy(BENCHMARK_DIR / f"{name}.txt", data)
    out = _study(tmp_path, sizes=(6,), test_count=1, benchmark_dir=data)
    results = pd.read_csv(out / "ppo_results.csv")
    assert set(results.suite) == {"generated_6x6", "ft06", "la01_la05_transfer"}
    by_suite = results.groupby("suite").method.apply(set)
    assert "maskable_ppo" in by_suite["ft06"]
    # la01 has 10 jobs; a 6-output PPO head cannot act on it, so only rules appear.
    assert "maskable_ppo" not in by_suite["la01_la05_transfer"]
    assert "spt" in by_suite["la01_la05_transfer"]


@needs_sb3
def test_study_merges_prior_reinforce_rows_for_included_instances_only(tmp_path):
    prior = tmp_path / "reinforce.csv"
    shared = dict(suite="generated_2x2", seed=0, makespan=9, weighted_tardiness=2.0,
                  net_revenue=3.0, training_size=2, training_updates=5, batch_size=4)
    pd.DataFrame([
        {**shared, "method": "reinforce_sparse", "instance": "gen_2x2_2000001"},
        {**shared, "method": "reinforce_dense", "instance": "elsewhere"},
        {**shared, "method": "initial_dense", "instance": "gen_2x2_2000001"},
    ]).to_csv(prior, index=False)
    results = pd.read_csv(_study(tmp_path, reinforce_results=prior) / "ppo_results.csv")
    merged = results[results.method.str.startswith(("reinforce_", "initial_"))]
    assert list(zip(merged.method, merged.instance)) == [("reinforce_sparse", "gen_2x2_2000001")]
    assert merged.iloc[0].training_episodes == 20
    assert merged.iloc[0].reward_mode == "sparse"


@needs_sb3
def test_cli_runs_a_tiny_study(run_module, tmp_path):
    result = run_module("rl_scheduler.agents.maskable_ppo", "--episodes", 1, "--seeds", 0,
                        "--sizes", 2, "--test-count", 1, "--out", tmp_path / "cli",
                        "--reinforce-results", tmp_path / "none.csv")
    assert result.returncode == 0, result.stderr
    assert "Completed PPO comparison" in result.stdout
    assert (tmp_path / "cli" / "ppo_comparison.csv").exists()
