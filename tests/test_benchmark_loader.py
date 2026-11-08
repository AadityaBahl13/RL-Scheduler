import pytest

from rl_scheduler.data.benchmark_loader import (
    create_demo_instance,
    inject_synthetic_job_values,
    load_benchmark_instances,
    parse_job_shop_text,
    stable_seed,
)


def _ops(instance):
    return [[(op.machine_id, op.processing_time) for op in job.operations] for job in instance.jobs]


def test_parse_machine_time_pairs():
    instance = parse_job_shop_text("2 2\n0 3 1 2\n1 4 0 2\n", "toy")

    assert instance.name == "toy"
    assert instance.num_machines == 2
    assert _ops(instance) == [[(0, 3), (1, 2)], [(1, 4), (0, 2)]]


def test_parse_pairs_split_across_lines():
    instance = parse_job_shop_text("2 2\n0 3\n1 2\n1 4\n0 2\n")
    assert _ops(instance) == [[(0, 3), (1, 2)], [(1, 4), (0, 2)]]


def test_parse_processing_time_matrix():
    instance = parse_job_shop_text("2 2\n3 2\n4 2\n")
    assert _ops(instance) == [[(0, 3), (1, 2)], [(0, 4), (1, 2)]]


def test_parse_triplets():
    instance = parse_job_shop_text("2 2\n0 0 3\n1 1 4\n0 1 2\n1 0 2\n")
    assert _ops(instance) == [[(0, 3), (1, 2)], [(1, 4), (0, 2)]]


def test_parse_or_library_format_with_description_and_multiple_instances():
    text = """ +++++++++++++++++++
 instance ft02
 +++++++++++++++++++
 Some 2x2 instance from 1963
 2 2
 0 3 1 2
 1 4 0 2
 +++++++++++++++++++
 instance other
 3 3
"""
    instance = parse_job_shop_text(text)
    assert _ops(instance) == [[(0, 3), (1, 2)], [(1, 4), (0, 2)]]


def test_parse_taillard_format_converts_one_indexed_machines():
    text = """Nb of jobs, Nb of Machines, Time seed, Machine seed, Upper bound, Lower bound
 2 2 1 1 7 7
Times
 3 2
 4 2
Machines
 1 2
 2 1
"""
    instance = parse_job_shop_text(text)
    assert _ops(instance) == [[(0, 3), (1, 2)], [(1, 4), (0, 2)]]


@pytest.mark.parametrize(
    "text",
    ["", "no numbers here", "2 2\n1 2 3\n", "0 2\n", "2 2\n0 3 1 2 1 4 0 2 9\n"],
)
def test_malformed_text_raises(text):
    with pytest.raises(ValueError):
        parse_job_shop_text(text)


def test_inject_synthetic_job_values_sets_deadlines_and_penalty():
    original = create_demo_instance()
    instance = inject_synthetic_job_values(original, seed=7)

    assert all(job.revenue > 0 for job in instance.jobs)
    assert all(job.deadline > job.total_processing_time for job in instance.jobs)
    assert all(job.lateness_penalty > 0 for job in instance.jobs)
    assert instance is not original
    assert original.jobs[0].revenue == 50.0  # input is left untouched


def test_inject_synthetic_job_values_is_deterministic():
    a = inject_synthetic_job_values(create_demo_instance(), seed=3)
    b = inject_synthetic_job_values(create_demo_instance(), seed=3)
    assert [(j.revenue, j.deadline) for j in a.jobs] == [(j.revenue, j.deadline) for j in b.jobs]


def test_stable_seed_is_a_fixed_value():
    # A hard-coded value guards against regressing to hash(), which differs per process.
    assert stable_seed("ta01") == 86281


def test_bundled_benchmarks_load_and_agree():
    benchmarks = {b["name"]: b["instance"] for b in load_benchmark_instances()}
    assert {"or_library_demo", "taillard_demo"} <= set(benchmarks)
    assert _ops(benchmarks["or_library_demo"]) == _ops(benchmarks["taillard_demo"])


def test_unparseable_files_are_skipped_with_warning(tmp_path):
    (tmp_path / "good.txt").write_text("1 1\n0 5\n")
    (tmp_path / "bad.txt").write_text("garbage")

    with pytest.warns(UserWarning, match="bad.txt"):
        benchmarks = load_benchmark_instances(tmp_path)
    assert [b["name"] for b in benchmarks] == ["good"]


def test_empty_directory_falls_back_to_demo(tmp_path):
    benchmarks = load_benchmark_instances(tmp_path)
    assert [b["source"] for b in benchmarks] == ["demo"]


def test_demo_instance_has_the_documented_routing_and_economics():
    instance = create_demo_instance()

    assert instance.name == "demo_3x2"
    assert instance.num_machines == 2
    assert [job.total_processing_time for job in instance.jobs] == [5, 6, 5]
    assert _ops(instance) == [
        [(0, 3), (1, 2)],
        [(1, 4), (0, 2)],
        [(0, 2), (1, 3)],
    ]
    assert [
        (job.revenue, job.deadline, job.lateness_penalty) for job in instance.jobs
    ] == [(50, 8, 10), (65, 10, 12), (60, 9, 11)]


def test_parser_ignores_comments_and_blank_lines():
    text = """
# note
  2   2

0 3 1 2
1 4 0 2
"""

    instance = parse_job_shop_text(text, "messy")

    assert _ops(instance) == [[(0, 3), (1, 2)], [(1, 4), (0, 2)]]
