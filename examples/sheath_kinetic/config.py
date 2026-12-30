"""Parameters shared by the kinetic sheath simulation and plots."""

import argparse
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Config:
    nx: int = 10
    ny: int = 125
    nvx: int = 30
    nvy: int = 110
    ngc: int = 3
    Lx: float = 20.0
    Ly: float = 20.0

    me: float = 1.0
    mi: float = 2 * 1836.0
    Te: float = 1.0
    Ti: float = 0.1
    shape_factor: float = 2.5
    eps_plasma: float = 1.0
    eps_wall: float = 4.0
    y_wall: float = 2.5

    dt: float = 0.05
    total_steps: int = 30000
    diag_steps: int = 300
    out_dir: str = "data/sheath_kinetic"

    # Velocity bounds in thermal speed units.
    electron_origin = (-4, -5)
    electron_size = (8, 10)
    ion_origin = (-4, -15)
    ion_size = (8, 16)

    @property
    def electron_grid(self):
        return (
            tuple(v * self.v_th_e for v in self.electron_origin),
            tuple(v * self.v_th_e for v in self.electron_size),
        )

    @property
    def ion_grid(self):
        return (
            tuple(v * self.v_th_i for v in self.ion_origin),
            tuple(v * self.v_th_i for v in self.ion_size),
        )

    @property
    def v_th_e(self):
        return math.sqrt(self.Te / self.me)

    @property
    def v_th_i(self):
        return math.sqrt(self.Ti / self.mi)

    @property
    def u0(self):
        return math.sqrt(self.Te / self.mi)

    @property
    def phi_w(self):
        return -math.log(math.sqrt(self.mi / (2 * math.pi * self.me)))


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ci", action="store_true", help="use the small 20-step regression case"
    )
    if parser.parse_args().ci:
        return Config(
            nx=8,
            ny=32,
            nvx=16,
            nvy=32,
            total_steps=20,
            diag_steps=10,
            out_dir="data/ci/sheath_kinetic",
        )
    return Config()
