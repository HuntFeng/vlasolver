"""Summarize vlasolver HDF5 output as small JSON checksums for regression testing.

For every ``*.h5`` file in a directory and every dataset under ``VTKHDF/CellData`` this
records the sum, the sum of absolute values, the minimum and the maximum.

Usage:
    uv run python tests/checksum.py OUTPUT_DIR [-o checksums.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np

STATS = ("sum", "abs_sum", "min", "max")


def checksum_file(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with h5py.File(path, "r") as f:
        group = f["VTKHDF/CellData"]
        for name in sorted(group):
            a = np.asarray(group[name], dtype=np.float64)
            out[name] = {
                "sum": float(a.sum()),
                "abs_sum": float(np.abs(a).sum()),
                "min": float(a.min()),
                "max": float(a.max()),
                "size": int(a.size),
            }
    return out


def checksum_dir(directory: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Checksums for every .h5 file below ``directory``, keyed by relative path."""
    files = sorted(Path(directory).rglob("*.h5"))
    return {p.relative_to(directory).as_posix(): checksum_file(p) for p in files}


def compare(actual: dict, reference: dict, rtol: float) -> list[str]:
    """Return a list of human-readable mismatches (empty means a pass).

    ``sum`` and ``abs_sum`` are compared on the scale of ``abs_sum``; ``min`` and ``max`` on
    the scale of ``max(|min|, |max|)``. This avoids false failures when a sum cancels to
    nearly zero (for example the potential or charge density).
    """
    errors: list[str] = []
    missing = sorted(set(reference) - set(actual))
    extra = sorted(set(actual) - set(reference))
    if missing:
        errors.append(f"missing files: {missing}")
    if extra:
        errors.append(f"unexpected files: {extra}")
    for fname in sorted(set(reference) & set(actual)):
        ref_f, act_f = reference[fname], actual[fname]
        if set(ref_f) != set(act_f):
            errors.append(
                f"{fname}: fields {sorted(act_f)} != reference {sorted(ref_f)}"
            )
        for field in sorted(set(ref_f) & set(act_f)):
            r, a = ref_f[field], act_f[field]
            if r["size"] != a["size"]:
                errors.append(f"{fname}:{field}: size {a['size']} != {r['size']}")
                continue
            peak = max(abs(r["min"]), abs(r["max"]))
            scales = {
                "sum": r["abs_sum"],
                "abs_sum": r["abs_sum"],
                "min": peak,
                "max": peak,
            }
            for stat in STATS:
                diff = abs(a[stat] - r[stat])
                tol = rtol * scales[stat]
                if not math.isfinite(a[stat]) or diff > tol:
                    rel = diff / scales[stat] if scales[stat] else math.inf
                    errors.append(
                        f"{fname}:{field}:{stat}: {a[stat]!r} vs ref {r[stat]!r} (rel diff {rel:.3e} > {rtol:.1e})"
                    )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path, help="write JSON here instead of stdout"
    )
    args = parser.parse_args()
    text = json.dumps(checksum_dir(args.directory), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
