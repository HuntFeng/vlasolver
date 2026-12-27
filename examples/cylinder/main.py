from pathlib import Path
import sys

import numpy as np
import vlasolver as vls

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import Config, beam, parse_config


def cylinder(x, y):
    return (x - 0.375)**2 + y**2 - 0.125**2


if __name__ == "__main__":
    cfg = parse_config(
        Config("data/cylinder", 160, 50, 120, 50, 5e-4, 300, 3, 1., 0.5),
        Config("data/ci/cylinder", 32, 16, 16, 16, 5e-4, 20, 10, 1., 0.5),
    )
    with vls.session():
        beam(cfg, cylinder, -20 / 0.3, 1., vls.Poisson1stOrder(), ["ni", "phi", "Ex"])
