"""Download the OR-Library and Taillard job-shop benchmarks into ``data/``.

Sources
- OR-Library ``jobshop1.txt`` (Beasley): 82 instances (abz, ft, la, orb, swv, yn).
- Taillard ta01-ta80, via the JSPLIB mirror (github.com/tamy0612/JSPLIB), stored
  in the same OR-Library ``machine time`` pair format with 0-indexed machines.
- JSPLIB ``instances.json``: optimal makespans, or lower/upper bounds when the
  optimum is unknown.

Each instance is written to its own file so ``load_benchmark_instances`` can load
a whole directory. The small default evaluation suite in ``data/benchmarks``
(ft06 and la01-la05) is copied from the OR-Library set.

Usage: ``python scripts/fetch_benchmarks.py``
"""

from __future__ import annotations

import json
import re
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OR_LIBRARY_URL = "http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt"
JSPLIB_URL = "https://raw.githubusercontent.com/tamy0612/JSPLIB/master"
DEFAULT_SUITE = ["ft06", "la01", "la02", "la03", "la04", "la05"]


def _download(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def split_or_library(text: str) -> dict[str, str]:
    """Split the multi-instance ``jobshop1.txt`` into ``{name: file_text}``."""
    instances: dict[str, str] = {}
    blocks = re.split(r"^\s*instance\s+", text, flags=re.MULTILINE)[1:]
    for block in blocks:
        lines = block.splitlines()
        name = lines[0].strip()
        description = []
        numeric = []
        for line in lines[1:]:
            stripped = line.strip()
            if re.fullmatch(r"\d+(\s+\d+)*", stripped):
                numeric.append(" ".join(stripped.split()))
            elif numeric:
                break  # end of this instance's data
            elif stripped and not stripped.startswith("+"):
                description.append(stripped)
        header = [f"# instance {name}"] + [f"# {line}" for line in description]
        instances[name] = "\n".join(header + numeric) + "\n"
    return instances


def main() -> None:
    or_dir = DATA / "or_library"
    ta_dir = DATA / "taillard"
    bench_dir = DATA / "benchmarks"
    for directory in (or_dir, ta_dir, bench_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print("Downloading OR-Library jobshop1.txt ...")
    for name, body in split_or_library(_download(OR_LIBRARY_URL)).items():
        (or_dir / f"{name}.txt").write_text(body, encoding="utf-8")

    print("Downloading JSPLIB metadata and Taillard instances ...")
    metadata = json.loads(_download(f"{JSPLIB_URL}/instances.json"))
    best_known = {}
    for entry in metadata:
        record = {"jobs": entry["jobs"], "machines": entry["machines"]}
        if entry.get("optimum") is not None:
            record["optimum"] = entry["optimum"]
        if entry.get("bounds"):
            record["lower_bound"] = entry["bounds"]["lower"]
            record["upper_bound"] = entry["bounds"]["upper"]
        best_known[entry["name"]] = record
        if re.fullmatch(r"ta\d+", entry["name"]):
            body = _download(f"{JSPLIB_URL}/{entry['path']}")
            lines = [line for line in body.splitlines() if line.strip()]
            text = f"# instance {entry['name']} (Taillard 1993, via JSPLIB)\n"
            text += "\n".join(" ".join(line.split()) for line in lines if not line.startswith("#"))
            (ta_dir / f"{entry['name']}.txt").write_text(text + "\n", encoding="utf-8")

    (DATA / "best_known.json").write_text(
        json.dumps(best_known, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    for name in DEFAULT_SUITE:
        shutil.copy(or_dir / f"{name}.txt", bench_dir / f"{name}.txt")

    print(
        f"Wrote {len(list(or_dir.glob('*.txt')))} OR-Library and "
        f"{len(list(ta_dir.glob('*.txt')))} Taillard instances."
    )


if __name__ == "__main__":
    main()
