from pathlib import Path
import sys

import numpy as np
import vlasolver as vls

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import centers, evolve, parse_config
from sheath_common import initialize_particles, simulation
from sheath_kinetic.config import SheathConfig


def run(cfg):
    sim = simulation(cfg)
    _, y = centers(sim.grid, cfg.ngc)
    phi = cfg.phi_w * np.exp(-y / cfg.shape_factor)
    sim.set_eta(np.broadcast_to(y + 1., sim.grid.shape[:2]).copy())
    sim.set_phi(np.broadcast_to(phi, sim.grid.shape[:2]).copy())
    initialize_particles(sim, cfg, phi, np.ones_like(y, dtype=bool), absorbing=False)
    sim.add(vls.bc.Potential(x="periodic", y_low=("dirichlet", cfg.phi_w), y_high="dirichlet"))
    sim.set_poisson_solver(vls.Poisson1stOrder())
    evolve(sim, cfg, ["ni", "ne", "phi", "fi", "fe"])


if __name__ == "__main__":
    cfg = parse_config(
        SheathConfig(),
        SheathConfig(nx=8, ny=32, nvx=16, nvy=32, total_steps=20, diag_steps=10, out_dir="data/ci/sheath"),
    )
    with vls.session():
        run(cfg)
