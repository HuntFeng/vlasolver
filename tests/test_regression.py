"""Toy-size regression tests: run every example and compare HDF5 checksums to references.

See README.md for native OpenMP and CUDA build instructions. Run all cases with:

    uv run --no-sync pytest tests --build-dir build-native --rtol=1e-8

Regenerate references only after an intentional change in results:

    uv run --no-sync pytest tests --build-dir build-native --update-references

All nine toy cases match the OpenMP references on both OpenMP and CUDA at rtol=1e-8.
The former cylinder and sheath_rough_wall differences came from ghosts reading unfinished
potential values and from nonconverged closest-point iterations in ghost reconstruction.
Phase 1.7 checked all saved cells including ghosts at steps 0, 10 and 20. The maximum
absolute differences were 5.91e-12 for cylinder and 3.20e-14 for sheath_rough_wall.
A second CUDA cylinder run reproduced every saved field exactly. The distance correction
also changed advection and sheath_oml, whose circular interfaces were checked analytically.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from checksum import checksum_dir, compare

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / "tests" / "reference"


@dataclass(frozen=True)
class Case:
    name: str  # test id and reference file name
    ini: str | None = None  # path relative to ROOT; None means the executable takes `args`
    args: tuple[str, ...] = ()
    exe: str | None = None  # executable name, defaults to `name`

    @property
    def executable(self) -> str:
        return self.exe or self.name


CASES = [
    Case("advection", args=("16",)),
    # 2nd-order Poisson solver alone (Cho 2019, Example 4.2); 16x16 and 32x32 both contain
    # case 3/4 cells, so these pin down the interface stencils
    Case("poisson", args=("16",)),
    Case("poisson_32", args=("32",), exe="poisson"),
    Case("cylinder", ini="examples/cylinder/input_ci.ini"),
    Case("star", ini="examples/star/input_ci.ini"),
    Case("sheath", ini="examples/sheath/input_ci.ini"),
    Case("sheath_kinetic", ini="examples/sheath_kinetic/input_ci.ini"),
    Case("sheath_rough_wall", ini="examples/sheath_rough_wall/input_ci.ini"),
    Case("sheath_oml", ini="examples/sheath_oml/input_ci.ini"),
]


def localize_ini(src: Path, dst: Path, out_dir: Path) -> None:
    """Copy an ini file, sending output to `out_dir` and making repo-relative paths absolute."""
    lines = []
    for line in src.read_text().splitlines():
        m = re.match(r"^(\s*)(\w+)(\s*=\s*)(.*?)\s*$", line)
        if m:
            indent, key, eq, value = m.groups()
            if key == "folder":
                value = str(out_dir)
            elif value.startswith("examples/"):
                value = str(ROOT / value)
            line = f"{indent}{key}{eq}{value}"
        lines.append(line)
    dst.write_text("\n".join(lines) + "\n")


def run_case(case: Case, build_dir: Path, runner: list[str], workdir: Path) -> Path:
    exe = build_dir / case.executable
    if not exe.exists():
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail(f"{exe} not built")
        pytest.skip(f"{exe} not built")
    out_dir = workdir / "out"
    if case.ini:
        ini = workdir / "input.ini"
        localize_ini(ROOT / case.ini, ini, out_dir)
        cmd = [*runner, str(exe), str(ini)]
    else:
        # advection/poisson write to ./data/<name> relative to the working directory
        out_dir = workdir / "data" / case.executable
        cmd = [*runner, str(exe), *case.args]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        pytest.fail(f"{' '.join(cmd)} exited with {proc.returncode}\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return out_dir


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_regression(case, build_dir, runner, rtol, update_references, tmp_path):
    out_dir = run_case(case, build_dir, runner, tmp_path)
    actual = checksum_dir(out_dir)
    assert actual, f"no HDF5 output found in {out_dir}"

    ref_path = REFERENCE_DIR / f"{case.name}.json"
    if update_references:
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        return

    if not ref_path.exists():
        pytest.fail(f"no reference {ref_path}; run with --update-references")
    errors = compare(actual, json.loads(ref_path.read_text()), rtol)
    assert not errors, "\n".join(errors[:50])


def test_sheath_kinetic_python(tmp_path, runner, rtol):
    """Check the Python port against the same immutable C++ reference."""
    script = ROOT / "examples/sheath_kinetic/main.py"
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    proc = subprocess.run(
        [*runner, sys.executable, str(script), "--ci"], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert re.findall(r"^step (\d+) t=", proc.stderr, re.MULTILINE) == ["10", "20"]
    actual = checksum_dir(tmp_path / "data/ci/sheath_kinetic")
    expected = json.loads((REFERENCE_DIR / "sheath_kinetic.json").read_text())
    errors = compare(actual, expected, rtol)
    assert not errors, "\n".join(errors[:50])
