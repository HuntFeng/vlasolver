"""Cho et al. Example 4.2 grid and interface."""

import argparse
from pathlib import Path

import numpy as np

G = 3
ORIGIN = (-1.0, -1.0)
SIZE = (2.0, 2.0)
RESOLUTIONS = (16, 32, 64, 128, 256)


def surface(x, y):
    dx = x - 0.02 * np.sqrt(5)
    dy = y - 0.02 * np.sqrt(3)
    return np.hypot(dx, dy) - (0.5 + 0.15 * np.sin(5 * np.arctan2(dy, dx)))


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ci", action="store_true", help="use only the two coarsest grids"
    )
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out_dir = args.out_dir or (
        Path("data/ci/poisson") if args.ci else Path(__file__).resolve().parent
    )
    return out_dir, RESOLUTIONS[:2] if args.ci else RESOLUTIONS
