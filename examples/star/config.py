import argparse
from dataclasses import dataclass

import numpy as np

CENTER = (0.5, 0.5)


@dataclass(frozen=True)
class Config:
    n: tuple[int, int, int, int] = (128, 128, 120, 50)
    ngc: int = 3
    Lx: float = 1.0
    Ly: float = 1.0
    dt: float = 0.0005
    total_steps: int = 1000
    diag_steps: int = 10
    out_dir: str = "data/star"


def star(x, y):
    radius = np.sqrt((x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2)
    angle = np.arctan2(y - CENTER[1], x - CENTER[0])
    return radius - (0.15 + 0.04 * np.sin(4 * angle))


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ci", action="store_true", help="use the small regression case"
    )
    if parser.parse_args().ci:
        return Config(
            n=(32, 32, 16, 16), total_steps=4, diag_steps=2, out_dir="data/ci/star"
        )
    return Config()
