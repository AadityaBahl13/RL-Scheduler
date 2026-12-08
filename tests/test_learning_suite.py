"""Tests for the A2C, Double DQN and cross-entropy-method agents and their study runner."""

import shutil
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from conftest import BENCHMARK_DIR, assert_feasible_schedule
from rl_scheduler.agents import learning_suite as suite_module
from rl_scheduler.agents.learning_suite import (
    CEM_INSTANCES_PER_GENERATION,
    CEM_POPULATION,
    FEATURES,
    A2CAgent,
    ActorCritic,
    DQNAgent,
    JobQNetwork,
    LinearAgent,
    _dqn_update,
    _evaluate,
    _linear_return,
    _scaled_returns,
    run_study,
    train_a2c,
    train_cem,
    train_dqn,
)
from rl_scheduler.agents.reinforce import features
from rl_scheduler.data.generator import generate_instance
from rl_scheduler.envs.job_shop_env import JobShopEnv


def _relabeled(instance, order):
    """The same shop with its jobs listed in ``order``."""
    reordered = deepcopy(instance)
    reordered.jobs = [deepcopy(instance.jobs[i]) for i in order]
    for index, job in enumerate(reordered.jobs):
        job.job_id = index
    return reordered


def _make_agents():
    torch.manual_seed(0)
    return {
        "a2c": A2CAgent(ActorCritic().eval()),
        "dqn": DQNAgent(JobQNetwork().eval()),
        "linear": LinearAgent(np.random.default_rng(0).normal(size=FEATURES)),
    }


def _same_weights(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


# --- Networks ---------------------------------------------------------------


def test_actor_critic_scores_each_job_and_returns_one_value():
    model = ActorCritic()
    logits, value = model(features(JobShopEnv(generate_instance(5, 3, 1))))
    assert logits.shape == (5,)
    assert value.shape == ()


def test_networks_handle_any_job_count_with_the_same_weights():
    actor_critic, q_network = ActorCritic(), JobQNetwork()
    for jobs in (1, 3, 8):
        state = features(JobShopEnv(generate_instance(jobs, 2, jobs)))
        assert actor_critic(state)[0].shape == (jobs,)
        assert q_network(state).shape == (jobs,)


def test_relabeling_jobs_permutes_scores_and_leaves_the_critic_value_unchanged():
    original = generate_instance(4, 3, 77)
    order = [2, 0, 3, 1]
    left = features(JobShopEnv(original))
    right = features(JobShopEnv(_relabeled(original, order)))
    actor_critic, q_network = ActorCritic(), JobQNetwork()
    with torch.no_grad():
        logits_l, value_l = actor_critic(left)
        logits_r, value_r = actor_critic(right)
        np.testing.assert_allclose(logits_r, logits_l[order], rtol=1e-5, atol=1e-6)
        assert value_r.item() == pytest.approx(value_l.item(), rel=1e-5, abs=1e-6)
        np.testing.assert_allclose(q_network(right), q_network(left)[order], rtol=1e-5, atol=1e-6)


# --- Agents -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["a2c", "dqn", "linear"])
@pytest.mark.parametrize("greedy", [True, False])
def test_agents_only_choose_valid_jobs_and_finish_feasible_schedules(name, greedy):
    agent = _make_agents()[name]
    env = JobShopEnv(generate_instance(4, 3, 9))
    env.reset()
    env.step(0), env.step(0), env.step(0)  # job 0 is now finished and masked out
    torch.manual_seed(1)
    while not env.simulator.done:
        mask = env.action_masks()
        action = agent.act(env, greedy=greedy)
        assert mask[action]
        env.step(action)
    assert_feasible_schedule(env.simulator)


@pytest.mark.parametrize("name", ["a2c", "dqn", "linear"])
def test_greedy_action_is_deterministic(name):
    agent = _make_agents()[name]
    env = JobShopEnv(generate_instance(5, 3, 4))
    env.reset()
    assert len({agent.act(env, greedy=True) for _ in range(5)}) == 1


def test_greedy_agents_pick_the_highest_scoring_valid_job():
    agents = _make_agents()
    env = JobShopEnv(generate_instance(5, 3, 6))
    env.reset()
    state = features(env)
    with torch.no_grad():
        a2c_scores = agents["a2c"].model(state)[0].numpy()
        dqn_scores = agents["dqn"].model(state).numpy()
    linear_scores = state.numpy() @ agents["linear"].weights
    assert agents["a2c"].act(env) == int(np.argmax(a2c_scores))
    assert agents["dqn"].act(env) == int(np.argmax(dqn_scores))
    assert agents["linear"].act(env) == int(np.argmax(linear_scores))


def test_agent_acting_does_not_build_gradients():
    agents = _make_agents()
    env = JobShopEnv(generate_instance(3, 3, 2))
    env.reset()
    for name in ("a2c", "dqn"):
        agents[name].act(env, greedy=False)
        assert all(p.grad is None for p in agents[name].model.parameters())


# --- Learning-rule helpers --------------------------------------------------


def test_scaled_returns_are_undiscounted_reward_to_go():
    np.testing.assert_allclose(_scaled_returns([1, -2, 4], 2.0), [1.5, 1.0, 2.0])
    assert _scaled_returns([5.0], 5.0).tolist() == [1.0]


def _transition(num_jobs, action, reward, done, next_mask=None):
    rng = np.random.default_rng(action)
    state = rng.normal(size=(num_jobs, FEATURES)).astype(np.float32)
    next_state = rng.normal(size=(num_jobs, FEATURES)).astype(np.float32)
    mask = np.ones(num_jobs, dtype=bool)
    next_mask = mask.copy() if next_mask is None else next_mask
    return (state, mask, action, reward, next_state, next_mask, done)


def test_dqn_update_moves_terminal_q_values_toward_their_rewards():
    torch.manual_seed(0)
    online, target = JobQNetwork(), JobQNetwork()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.01)
    batch = [_transition(3, a, r, done=True) for a, r in [(0, 1.0), (1, -0.5), (2, 0.25)]]

    def error():
        with torch.no_grad():
            return sum(abs(online(torch.as_tensor(s))[a].item() - r) for s, _, a, r, *_ in batch)

    before = error()
    for _ in range(200):
        _dqn_update(online, target, optimizer, batch)
    assert error() < 0.1 * before


def test_dqn_update_softly_tracks_the_online_network():
    torch.manual_seed(0)
    online, target = JobQNetwork(), JobQNetwork()
    old_target = {k: v.clone() for k, v in target.state_dict().items()}
    optimizer = torch.optim.SGD(online.parameters(), lr=0.1)
    _dqn_update(online, target, optimizer, [_transition(3, 0, 1.0, done=False)])
    new_online = online.state_dict()
    for key, value in target.state_dict().items():
        expected = old_target[key] + 0.01 * (new_online[key] - old_target[key])
        torch.testing.assert_close(value, expected)


def test_double_dqn_bootstrap_ignores_masked_next_actions():
    """The target must bootstrap from the best *valid* next job, never a finished one."""
    online, target = JobQNetwork(), JobQNetwork()
    for net in (online, target):
        for parameter in net.parameters():
            torch.nn.init.zeros_(parameter)
    # Make job scores depend only on the first feature, so the largest feature wins.
    with torch.no_grad():
        for net in (online, target):
            net.net[0].weight[0, 0] = 1.0
            net.net[2].weight[0, 0] = 1.0
            net.net[4].weight[0, 0] = 1.0
    state = np.zeros((3, FEATURES), dtype=np.float32)
    next_state = np.zeros((3, FEATURES), dtype=np.float32)
    next_state[:, 0] = [5.0, 1.0, 2.0]  # job 0 scores highest but is finished
    next_mask = np.array([False, True, True])
    batch = [(state, np.ones(3, bool), 0, 0.0, next_state, next_mask, False)]

    with torch.no_grad():
        expected_bootstrap = target(torch.as_tensor(next_state))[2].item()
    captured = {}
    original = torch.nn.functional.smooth_l1_loss

    def spy(current, expected):
        captured["expected"] = expected
        return original(current, expected)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.nn.functional, "smooth_l1_loss", spy)
        _dqn_update(online, target, torch.optim.SGD(online.parameters(), lr=0.0), batch)
    assert captured["expected"].item() == pytest.approx(expected_bootstrap)


def test_linear_return_is_scaled_net_revenue_of_the_same_rollout():
    instance = generate_instance(4, 3, 12)
    weights = np.random.default_rng(3).normal(size=FEATURES).astype(np.float32)
    scale = max(1.0, sum(job.revenue for job in instance.jobs))
    expected = _evaluate(LinearAgent(weights), instance)["net_revenue"] / scale
    assert _linear_return(instance, weights) == pytest.approx(expected)
    assert _linear_return(instance, weights, "sparse") == pytest.approx(expected)


def test_evaluate_reports_metrics_consistent_with_total_revenue():
    instance = generate_instance(4, 3, 8)
    for agent in _make_agents().values():
        result = _evaluate(agent, instance)
        assert set(result) == {"makespan", "weighted_tardiness", "net_revenue"}
        assert result["net_revenue"] + result["weighted_tardiness"] == pytest.approx(
            sum(job.revenue for job in instance.jobs))
        assert result["makespan"] >= instance.makespan_lower_bound()


# --- Trainers ---------------------------------------------------------------

TRAINERS = {"a2c": train_a2c, "dqn": train_dqn}


@pytest.mark.parametrize("name", ["a2c", "dqn"])
def test_neural_trainers_are_reproducible_and_change_the_weights(name):
    torch.manual_seed(5)
    initial = (ActorCritic() if name == "a2c" else JobQNetwork()).state_dict()
    kwargs = dict(size=3, episodes=4, seed=5, data_seed=40)
    if name == "dqn":
        kwargs["batch_size"] = 8  # 36 transitions; the default batch of 64 would never fill
    first = TRAINERS[name](**kwargs)
    second = TRAINERS[name](**kwargs)
    assert _same_weights(first.model.state_dict(), second.model.state_dict())
    assert not _same_weights(initial, first.model.state_dict())
    assert not first.model.training  # returned in eval mode
    for parameter in first.model.parameters():
        assert torch.isfinite(parameter).all()


@pytest.mark.parametrize("name", ["a2c", "dqn"])
def test_neural_trainers_depend_on_the_seed(name):
    a = TRAINERS[name](size=3, episodes=3, seed=0, data_seed=0)
    b = TRAINERS[name](size=3, episodes=3, seed=1, data_seed=0)
    assert not _same_weights(a.model.state_dict(), b.model.state_dict())


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_trainers_accept_both_reward_modes(mode):
    for trainer in (train_a2c, train_dqn):
        agent = trainer(size=2, episodes=2, seed=0, data_seed=0, reward_mode=mode)
        assert _evaluate(agent, generate_instance(2, 2, 99))["makespan"] > 0


def test_dqn_takes_a_gradient_step_even_before_the_replay_warmup():
    # 2 episodes of a 3x3 shop give 18 transitions, far below the 256 warm-up.
    torch.manual_seed(2)
    initial = JobQNetwork().state_dict()
    agent = train_dqn(size=3, episodes=2, seed=2, data_seed=0, batch_size=8)
    assert not _same_weights(initial, agent.model.state_dict())


def test_cem_is_reproducible_and_returns_a_linear_policy():
    kwargs = dict(size=2, episodes=CEM_POPULATION * CEM_INSTANCES_PER_GENERATION, seed=3, data_seed=0)
    first, second = train_cem(**kwargs), train_cem(**kwargs)
    assert isinstance(first, LinearAgent)
    assert first.weights.shape == (FEATURES,)
    np.testing.assert_array_equal(first.weights, second.weights)
    assert np.isfinite(first.weights).all()
    assert not np.allclose(first.weights, 0)


def test_cem_runs_one_generation_per_population_times_instances_episodes(monkeypatch):
    calls = []
    real = suite_module._linear_return

    def counting(instance, weights, reward_mode="dense"):
        calls.append(instance.name)
        return real(instance, weights, reward_mode)

    monkeypatch.setattr(suite_module, "_linear_return", counting)
    train_cem(size=2, episodes=1, seed=0, data_seed=0, population=4, elite_count=2,
              instances_per_generation=3)
    assert len(calls) == 4 * 3  # at least one generation, even with a tiny budget
    calls.clear()
    train_cem(size=2, episodes=4 * 3 * 2, seed=0, data_seed=10, population=4, elite_count=2,
              instances_per_generation=3)
    assert len(calls) == 4 * 3 * 2
    # Each generation trains on fresh, consecutive instances.
    assert sorted(set(calls)) == [f"gen_2x2_{s}" for s in range(10, 16)]


def test_cem_moves_toward_the_best_candidates(monkeypatch):
    """With a score that rewards weight[0], the learned mean must favour it."""
    monkeypatch.setattr(suite_module, "_linear_return",
                        lambda instance, weights, reward_mode="dense": float(weights[0]))
    agent = train_cem(size=2, episodes=10 * 24 * 4, seed=0, data_seed=0)
    assert agent.weights[0] > 1.0
    assert abs(agent.weights[0]) > np.abs(agent.weights[1:]).max()


@pytest.mark.parametrize("kwargs", [
    {"population": 1}, {"elite_count": 0}, {"elite_count": 24}, {"instances_per_generation": 0},
])
def test_cem_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError, match="CEM"):
        train_cem(size=2, episodes=1, seed=0, data_seed=0, **kwargs)


# --- Study runner -----------------------------------------------------------

TINY = dict(episodes=2, seeds=(0,), sizes=(2,), eval_sizes=("2x2",), test_count=2)


def _study(tmp_path, **overrides):
    out = tmp_path / "suite"
    kwargs = {**TINY, "out": out, "reinforce_results": tmp_path / "missing_reinforce.csv",
              "ppo_results": tmp_path / "missing_ppo.csv", **overrides}
    run_study(**kwargs)
    return out


@pytest.mark.parametrize("override", [
    {"algorithms": ()}, {"algorithms": ("ppo",)}, {"seeds": ()}, {"seeds": (-1,)},
    {"sizes": ()}, {"sizes": (0,)}, {"episodes": 0}, {"test_count": 0},
    {"reward_mode": "legacy"},
])
def test_study_rejects_invalid_configuration_before_writing(override, tmp_path):
    with pytest.raises(ValueError):
        _study(tmp_path, **override)
    assert not (tmp_path / "suite").exists()


def test_study_writes_results_for_every_algorithm_and_rule(tmp_path):
    out = _study(tmp_path, seeds=(0, 1))
    results = pd.read_csv(out / "learning_results.csv")
    learned = {"a2c", "dqn", "cem"}
    assert set(results.method) == learned | {"random", "spt", "edd", "mwkr", "fifo", "delay", "weighted_delay"}
    assert set(results.instance) == {"gen_2x2_2000000", "gen_2x2_2000001"}
    assert set(results.suite) == {"generated_2x2"}
    # Each learner: 2 seeds x 2 instances. Random: 2 seeds; other rules: one run.
    counts = results.groupby("method").size()
    assert all(counts[m] == 4 for m in learned) and counts["random"] == 4
    assert all(counts[m] == 2 for m in ("spt", "edd", "mwkr", "fifo"))
    assert not results.duplicated(["suite", "method", "seed", "instance"]).any()
    cem_budget = CEM_POPULATION * CEM_INSTANCES_PER_GENERATION
    assert (results.loc[results.method == "cem", "training_episodes"] == cem_budget).all()
    assert (results.loc[results.method == "a2c", "training_episodes"] == 2).all()
    assert results.loc[results.method == "spt", "training_episodes"].isna().all()

    summary = pd.read_csv(out / "learning_comparison.csv")
    for _, row in summary.iterrows():
        per_run = results[(results.suite == row.suite) & (results.method == row.method)].groupby(
            "seed").net_revenue.mean()
        assert row.net_revenue_mean == pytest.approx(per_run.mean())
        assert row.net_revenue_count == len(per_run)
    checkpoints = {p.name for p in out.glob("*.pt")}
    assert checkpoints == {f"{a}_2x2_seed{s}.pt" for a in learned for s in (0, 1)}


def test_study_reuses_matching_checkpoints_and_retrains_on_config_change(tmp_path, capsys, monkeypatch):
    out = _study(tmp_path, algorithms=("a2c", "cem"))
    first = pd.read_csv(out / "learning_results.csv")
    capsys.readouterr()

    calls = []
    for name in ("train_a2c", "train_cem"):
        real = getattr(suite_module, name)
        monkeypatch.setattr(suite_module, name,
                            lambda _real=real, _name=name, **kw: calls.append(_name) or _real(**kw))
    _study(tmp_path, algorithms=("a2c", "cem"))
    assert calls == []
    assert capsys.readouterr().out.count("Loading existing checkpoint") == 2
    pd.testing.assert_frame_equal(pd.read_csv(out / "learning_results.csv"), first)

    _study(tmp_path, algorithms=("a2c", "cem"), reward_mode="sparse")
    assert sorted(calls) == ["train_a2c", "train_cem"]


def test_study_merges_prior_reinforce_and_ppo_rows_for_the_same_instances(tmp_path):
    shared = dict(suite="generated_2x2", seed=0, makespan=10, weighted_tardiness=1.0, net_revenue=5.0)
    reinforce_csv = tmp_path / "reinforce.csv"
    pd.DataFrame([
        {**shared, "method": "reinforce_dense", "instance": "gen_2x2_2000000",
         "training_updates": 3, "batch_size": 4},
        {**shared, "method": "reinforce_sparse", "instance": "not_in_this_study",
         "training_updates": 3, "batch_size": 4},
        {**shared, "method": "random", "instance": "gen_2x2_2000000",
         "training_updates": 3, "batch_size": 4},
    ]).to_csv(reinforce_csv, index=False)
    ppo_csv = tmp_path / "ppo.csv"
    pd.DataFrame([{**shared, "method": "maskable_ppo", "instance": "gen_2x2_2000001",
                   "reward_mode": "sparse"}]).to_csv(ppo_csv, index=False)

    out = _study(tmp_path, algorithms=("cem",), reinforce_results=reinforce_csv, ppo_results=ppo_csv)
    results = pd.read_csv(out / "learning_results.csv")
    merged = results[results.method.isin(["reinforce_dense", "reinforce_sparse", "maskable_ppo"])]
    assert sorted(zip(merged.method, merged.instance)) == [
        ("maskable_ppo", "gen_2x2_2000001"), ("reinforce_dense", "gen_2x2_2000000")]
    dense = merged[merged.method == "reinforce_dense"].iloc[0]
    assert dense.training_episodes == 12 and dense.reward_mode == "dense"
    assert merged[merged.method == "maskable_ppo"].iloc[0].reward_mode == "sparse"
    # Rule rows in the prior file are not duplicated into this study.
    assert len(results[(results.method == "random")]) == 2


def test_six_by_six_learners_are_evaluated_on_the_lawrence_transfer_suite(tmp_path, monkeypatch):
    data = tmp_path / "benchmarks"
    data.mkdir()
    for name in ("ft06", "la01"):
        shutil.copy(BENCHMARK_DIR / f"{name}.txt", data)
    real_loader = suite_module.load_benchmark_instances
    monkeypatch.setattr(suite_module, "load_benchmark_instances", lambda: real_loader(data))
    out = _study(tmp_path, algorithms=("cem",), sizes=(6,),
                 eval_sizes=("6x6", "10x5"), test_count=1)
    results = pd.read_csv(out / "learning_results.csv")
    assert {"ft06", "la01_la05_transfer"} <= set(results.suite)
    assert "cem" in set(results.loc[results.suite == "la01_la05_transfer", "method"])


def test_cem_ablations_have_zero_excluded_weights_and_paired_results(tmp_path):
    methods = tuple(suite_module.CEM_EXCLUDED)
    out = _study(tmp_path, algorithms=methods)
    raw = pd.read_csv(out / "learning_results.csv")
    differences = pd.read_csv(out / "cem_revenue_differences.csv").set_index("instance")
    for method, excluded in suite_module.CEM_EXCLUDED.items():
        checkpoint = torch.load(out / f"{method}_2x2_seed0.pt", weights_only=True)
        assert all(checkpoint["weights"][i] == 0 for i in excluded)
    revenues = raw.pivot(index="instance", columns="method", values="net_revenue")
    for method in (*methods[1:], "weighted_delay"):
        np.testing.assert_allclose(differences[method], revenues.cem - revenues[method])
