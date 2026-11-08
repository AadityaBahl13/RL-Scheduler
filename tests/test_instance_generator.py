"""Tests for the Taillard-style random instance generator."""

import pytest

from conftest import BENCHMARK_DIR, assert_feasible_schedule
from rl_scheduler.baselines.dispatch_rules import DISPATCH_RULES, run_episode
from rl_scheduler.data.benchmark_loader import load_benchmark_instances, parse_job_shop_text
from rl_scheduler.data.generator import (
    TaillardLCG,
    format_or_library,
    generate_instance,
    generate_instances,
    generate_taillard_instance,
    main,
    write_instances,
)
from rl_scheduler.envs.job_shop_env import JobShopEnv

TAILLARD_DIR = BENCHMARK_DIR.parent / "taillard"


def _routing(instance):
    return [[(op.machine_id, op.processing_time) for op in job.operations] for job in instance.jobs]


def test_reproduces_published_ta01_from_taillards_seeds():
    generated = generate_taillard_instance(15, 15, time_seed=840612802, machine_seed=398197754)
    published = parse_job_shop_text((TAILLARD_DIR / "ta01.txt").read_text(), name="ta01")
    assert _routing(generated) == _routing(published)


def test_lcg_stays_in_range_and_rejects_bad_seeds():
    rng = TaillardLCG(12345)
    values = [rng.unif(3, 7) for _ in range(2000)]
    assert min(values) == 3 and max(values) == 7
    for seed in (0, -1, 2**31 - 1):
        with pytest.raises(ValueError):
            TaillardLCG(seed)


def test_every_job_visits_every_machine_once_with_times_in_range():
    instance = generate_instance(8, 5, seed=3)
    assert (instance.num_jobs, instance.num_machines) == (8, 5)
    for job in instance.jobs:
        assert sorted(op.machine_id for op in job.operations) == list(range(5))
        assert all(1 <= op.processing_time <= 99 for op in job.operations)
        assert [op.order for op in job.operations] == list(range(5))


def test_same_seed_same_instance_different_seed_different_instance():
    a = generate_instance(6, 6, seed=11)
    b = generate_instance(6, 6, seed=11)
    c = generate_instance(6, 6, seed=12)
    assert _routing(a) == _routing(b)
    assert [j.revenue for j in a.jobs] == [j.revenue for j in b.jobs]
    assert _routing(a) != _routing(c)


def test_synthetic_values_are_added_unless_disabled():
    with_values = generate_instance(5, 4, seed=0)
    plain = generate_instance(5, 4, seed=0, with_values=False)
    assert all(job.revenue > 0 and job.deadline > 0 for job in with_values.jobs)
    assert all(job.lateness_penalty > 0 for job in with_values.jobs)
    assert all(job.revenue == 0 for job in plain.jobs)


def test_generate_instances_uses_consecutive_seeds():
    batch = generate_instances(4, 5, 3, seed=100)
    assert [inst.name for inst in batch] == [f"gen_5x3_{s}" for s in range(100, 104)]
    assert _routing(batch[2]) == _routing(generate_instance(5, 3, seed=102))
    with pytest.raises(ValueError):
        generate_instances(0, 5, 3)


@pytest.mark.parametrize("kwargs", [{"num_jobs": 0}, {"num_machines": 0}, {"low": 5, "high": 4}])
def test_invalid_sizes_are_rejected(kwargs):
    params = {"num_jobs": 3, "num_machines": 3, "seed": 0, **kwargs}
    with pytest.raises(ValueError):
        generate_instance(**params)


def test_generated_instances_run_in_the_env_with_every_rule():
    for instance in generate_instances(3, 6, 4, seed=7):
        for rule in DISPATCH_RULES.values():
            env = JobShopEnv(instance)
            run_episode(env, rule, seed=0)
            assert env.simulator.done
            assert_feasible_schedule(env.simulator)


def test_or_library_round_trip(tmp_path):
    instance = generate_instance(7, 4, seed=5)
    parsed = parse_job_shop_text(format_or_library(instance), name=instance.name)
    assert _routing(parsed) == _routing(instance)

    write_instances(generate_instances(3, 7, 4, seed=0), tmp_path)
    loaded = load_benchmark_instances(tmp_path)
    assert [b["name"] for b in loaded] == ["gen_7x4_0", "gen_7x4_1", "gen_7x4_2"]


def test_cli_writes_requested_count(tmp_path, capsys):
    main(["--jobs", "4", "--machines", "3", "--count", "5", "--out", str(tmp_path / "g")])
    assert len(list((tmp_path / "g").glob("*.txt"))) == 5
    assert "Wrote 5 instances" in capsys.readouterr().out
