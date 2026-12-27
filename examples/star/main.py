from pathlib import Path
import sys

import numpy as np
import vlasolver as vls

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import Config, beam, parse_config


def star(x, y):
    radius = np.sqrt((x - 0.5)**2 + (y - 0.5)**2)
    angle = np.arctan2(y - 0.5, x - 0.5)
    return radius - (0.15 + 0.04 * np.sin(4 * angle))


if __name__ == "__main__":
    cfg = parse_config(
        Config("data/star", 128, 128, 120, 50, 5e-4, 1000, 10, 1., 1.),
        Config("data/ci/star", 32, 32, 16, 16, 5e-4, 4, 2, 1., 1.),
    )
    with vls.session():
        beam(cfg, star, -10 / 0.3, 0.2, vls.Poisson2ndOrder(), ["ni", "phi", "Ex", "Ey"])
