"""Run Python drivers against the original OpenMP field checksums."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from checksum import checksum_dir, compare

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / "tests" / "reference"


@pytest.mark.parametrize("case", [
    "cylinder", "poisson", "star", "sheath", "sheath_kinetic", "sheath_rough_wall", "sheath_oml",
])
def test_regression(case, tmp_path, runner, rtol, update_references):
    script = ROOT / "examples" / case / "main.py"
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    proc = subprocess.run(
        [*runner, sys.executable, str(script), "--ci"], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    if case == "sheath_kinetic":
        assert re.findall(r"^step (\d+) t=", proc.stderr, re.MULTILINE) == ["10", "20"]
    out_dir = tmp_path / "data/ci" / case
    actual = checksum_dir(out_dir)
    assert actual, f"no HDF5 output found in {out_dir}"

    ref_path = REFERENCE_DIR / f"{case}.json"
    if update_references:
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        return

    if not ref_path.exists():
        pytest.fail(f"no reference {ref_path}; run with --update-references")
    errors = compare(actual, json.loads(ref_path.read_text()), rtol)
    assert not errors, "\n".join(errors[:50])


def test_bound_density(monkeypatch):
    """The toy OML run has no trapped ions. Exercise a partially populated well."""
    import runpy
    from types import SimpleNamespace

    import numpy as np

    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    diagnostic = runpy.run_path(str(ROOT / "examples/sheath_oml/main.py"))["bound_density"]
    grid = SimpleNamespace(ngc=1, n=(2, 2, 3, 3))
    ion = SimpleNamespace(m=2., q=1., v_size=(6., 3.), v_origin=(-3., -1.5))
    phi = np.full((4, 4), -1.)
    phi[1, 2] = -2.
    phi[2, 1] = 0.
    eta = np.ones_like(phi)
    eta[2, 2] = -1.
    sim = SimpleNamespace(grid=grid, species=[None, ion], get_phi=lambda: phi,
                          get_eta=lambda: eta, get_f=lambda sp: np.ones((4, 4, 5, 5)))
    expected = np.zeros_like(phi)
    # Cell area is 2. At E=0 the ion is unbound.
    expected[1, 1:3] = [2., 6.]
    np.testing.assert_array_equal(diagnostic(sim), expected)
