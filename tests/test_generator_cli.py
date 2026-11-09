"""Real generator CLI and serialized-data boundaries."""

from rl_scheduler.data.benchmark_loader import load_benchmark_instances, parse_job_shop_text


MODULE = "rl_scheduler.data.generator"


def test_generation_cli_reproducibility_and_reload(run_module, tmp_path):
    paths = [tmp_path / "a", tmp_path / "b"]
    for path in paths:
        result = run_module(MODULE, "--jobs", 3, "--machines", 2, "--count", 2,
                            "--seed", 17, "--out", path)
        assert result.returncode == 0, result.stderr
        assert "Wrote 2 instances" in result.stdout
    names = [f"gen_3x2_{seed}.txt" for seed in (17, 18)]
    assert sorted(p.name for p in paths[0].iterdir()) == names
    for name in names:
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
        raw = parse_job_shop_text((paths[0] / name).read_text())
        assert all(j.revenue == 0 for j in raw.jobs)
        assert all(sorted(op.machine_id for op in j.operations) == [0, 1] for j in raw.jobs)
    loaded = [load_benchmark_instances(path) for path in paths]
    assert [b["instance"] for b in loaded[0]] == [b["instance"] for b in loaded[1]]
    assert all(j.revenue > 0 for b in loaded[0] for j in b["instance"].jobs)


def test_invalid_generation_cli_does_not_write_files(run_module, tmp_path):
    out = tmp_path / "invalid"
    result = run_module(MODULE, "--jobs", 0, "--machines", 2, "--out", out)
    assert result.returncode != 0
    assert "positive" in result.stderr
    assert not out.exists()
