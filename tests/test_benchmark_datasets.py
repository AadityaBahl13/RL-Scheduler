"""Tests for the bundled OR-Library / Taillard datasets and best-known table."""

import json

import pytest

from rl_scheduler.data.benchmark_loader import (
    best_known_makespan,
    load_benchmark_instances,
    load_best_known,
)
from conftest import BENCHMARK_DIR

DATA_DIR = BENCHMARK_DIR.parent


def test_default_suite_contains_ft06_and_la01_to_la05():
    names = {b["name"] for b in load_benchmark_instances()}
    assert {"ft06", "la01", "la02", "la03", "la04", "la05"} <= names


@pytest.mark.parametrize("subdir, expected", [("or_library", 82), ("taillard", 80)])
def test_full_sets_parse_with_published_dimensions(subdir, expected):
    table = load_best_known()
    benchmarks = load_benchmark_instances(DATA_DIR / subdir)

    assert len(benchmarks) == expected
    for benchmark in benchmarks:
        instance = benchmark["instance"]
        record = table[benchmark["name"]]
        assert (instance.num_jobs, instance.num_machines) == (record["jobs"], record["machines"])
        assert all(len(job.operations) == instance.num_machines for job in instance.jobs)


def test_known_optima_are_at_least_the_trivial_lower_bound():
    table = load_best_known()
    by_name = {b["name"]: b["instance"] for b in load_benchmark_instances(DATA_DIR / "or_library")}
    for name, instance in by_name.items():
        value = best_known_makespan(name, table)
        if value is not None:
            assert value >= instance.makespan_lower_bound()


def test_best_known_lookup():
    table = load_best_known()
    assert best_known_makespan("ft06", table) == 55
    assert best_known_makespan("la01", table) == 666
    assert best_known_makespan("ta01", table) == 1231
    assert best_known_makespan("not_an_instance", table) is None


def test_best_known_falls_back_to_upper_bound(tmp_path):
    path = tmp_path / "bk.json"
    path.write_text(json.dumps({"x": {"jobs": 2, "machines": 2, "lower_bound": 5, "upper_bound": 7}}))
    assert best_known_makespan("x", load_best_known(path)) == 7


def test_missing_best_known_file_gives_empty_table(tmp_path):
    assert load_best_known(tmp_path / "missing.json") == {}
