import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    n: tuple[int, int, int, int] = (64, 64, 64, 64)
    ngc: int = 3
    Lx: float = 20.0
    Ly: float = 20.0
    radius: float = 1.0
    mass_ratio: float = 100.0
    temperature_ratio: float = 1.0
    profile_radius: float = 40.0
    dt: float = 0.05
    total_steps: int = 2000
    diag_steps: int = 20
    out_dir: str = "data/sheath_oml"
    avg_start_step: int = 100

    def profile_parameters(self, *, rmax=None):
        return dict(
            a=self.radius,
            rmax=self.profile_radius if rmax is None else rmax,
            Tr=self.temperature_ratio,
            mr=self.mass_ratio,
            outer_bc="dirichlet",
        )


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ci", action="store_true", help="use the small regression case"
    )
    if parser.parse_args().ci:
        return Config(
            n=(32, 32, 16, 16),
            total_steps=4,
            diag_steps=2,
            out_dir="data/ci/sheath_oml",
            avg_start_step=0,
        )
    return Config()
