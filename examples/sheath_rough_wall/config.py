"""Parameters shared by the rough-wall sheath simulation and plots."""

import argparse
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Config:
    nx: int = 50
    ny: int = 100
    nvx: int = 50
    nvy: int = 50
    ngc: int = 3
    Lx: float = 20.0
    Ly: float = 20.0

    me: float = 1.0
    mi: float = 2 * 1836.0
    Te: float = 1.0
    Ti: float = 0.1
    shape_factor: float = 2.5
    eps_plasma: float = 1.0
    eps_wall: float = 1000.0
    wall: float = -4.0

    dt: float = 0.05
    total_steps: int = 3000
    diag_steps: int = 30
    out_dir: str = "data/sheath_rough_wall"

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

    # Dimensions in units of Lx.
    spike_spacing = 0.24
    spike_radius = 0.06

    @property
    def spike_centers(self):
        return tuple(0.13 + i * self.spike_spacing for i in range(4))


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ci", action="store_true", help="use the small 20-step regression case"
    )
    if parser.parse_args().ci:
        return Config(
            nx=32,
            ny=32,
            nvx=16,
            nvy=16,
            total_steps=20,
            diag_steps=10,
            out_dir="data/ci/sheath_rough_wall",
        )
    return Config()
