"""Offline tests for benchmark fetching; only the network boundary is replaced."""

import importlib.util
import io
import json
from pathlib import Path
from urllib.error import URLError

import pytest

from rl_scheduler.data.benchmark_loader import parse_job_shop_text


@pytest.fixture
def fetcher():
    path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_benchmarks.py"
    spec = importlib.util.spec_from_file_location("fetch_benchmarks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_pipeline_writes_parseable_files_and_metadata(fetcher, monkeypatch, tmp_path):
    # Small synthetic fixtures exercise the file format, not benchmark optima.
    archive = "\n".join(f"instance {name}\nDescription\n1 1\n0 3\n++++"
                        for name in fetcher.DEFAULT_SUITE)
    metadata = [
        {"name": "ft06", "jobs": 1, "machines": 1, "optimum": 3},
        {"name": "ta01", "jobs": 1, "machines": 1, "optimum": None,
         "bounds": {"lower": 3, "upper": 4}, "path": "instances/ta01"},
    ]
    responses = {
        fetcher.OR_LIBRARY_URL: archive,
        f"{fetcher.JSPLIB_URL}/instances.json": json.dumps(metadata),
        f"{fetcher.JSPLIB_URL}/instances/ta01": "# comment\n\n1 1\n0   4\n",
    }
    requests = []

    def urlopen(url, timeout):
        assert timeout > 0
        requests.append(url)
        return io.BytesIO(responses[url].encode())

    monkeypatch.setattr(fetcher.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetcher, "DATA", tmp_path)
    fetcher.main()
    assert set(requests) == set(responses)
    for name in fetcher.DEFAULT_SUITE:
        source = tmp_path / "or_library" / f"{name}.txt"
        assert source.read_bytes() == (tmp_path / "benchmarks" / source.name).read_bytes()
        assert parse_job_shop_text(source.read_text()).jobs[0].total_processing_time == 3
    taillard = parse_job_shop_text((tmp_path / "taillard/ta01.txt").read_text())
    assert taillard.jobs[0].total_processing_time == 4
    saved = json.loads((tmp_path / "best_known.json").read_text())
    assert saved["ft06"]["optimum"] == 3
    assert saved["ta01"] == {"jobs": 1, "machines": 1, "lower_bound": 3, "upper_bound": 4}


def test_download_error_is_not_silently_reported_as_success(fetcher, monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise URLError("offline test")

    monkeypatch.setattr(fetcher.urllib.request, "urlopen", fail)
    monkeypatch.setattr(fetcher, "DATA", tmp_path)
    with pytest.raises(URLError, match="offline test"):
        fetcher.main()
    assert not (tmp_path / "best_known.json").exists()


def test_split_archive_without_instances(fetcher):
    assert fetcher.split_or_library("description only\n") == {}
