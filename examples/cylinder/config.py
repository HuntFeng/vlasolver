import argparse
from dataclasses import dataclass

CENTER_X = 0.375
RADIUS = 0.125


@dataclass(frozen=True)
class Config:
    n: tuple[int, int, int, int] = (160, 50, 120, 50)
    ngc: int = 3
    Lx: float = 1.0
    Ly: float = 0.5
    dt: float = 0.0005
    total_steps: int = 300
    diag_steps: int = 3
    out_dir: str = "data/cylinder"


def cylinder(x, y):
    return (x - CENTER_X) ** 2 + y**2 - RADIUS**2


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ci", action="store_true", help="use the small regression case"
    )
    if parser.parse_args().ci:
        return Config(
            n=(32, 16, 16, 16),
            total_steps=20,
            diag_steps=10,
            out_dir="data/ci/cylinder",
        )
    return Config()
