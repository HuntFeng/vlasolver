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
    g = cfg.ngc
    x, y = centers(sim.grid, g)
    spacing = 0.24 * cfg.Lx
    spikes = 0.13 * cfg.Lx + np.arange(4) * spacing
    # First matching spike, falling back to the last in the outer ghost columns.
    xc = np.select([abs(x - c) <= spacing / 2 for c in spikes], spikes, default=spikes[-1])
    eta = (x - xc)**2 + y**2 - (0.06 * cfg.Lx)**2
    sim.set_eta(eta)
    wall = -4.
    phi = np.zeros_like(eta)
    phi[g:-g, g:-g] = np.where(eta[g:-g, g:-g] > 0, wall * np.exp(-y[g:-g] / cfg.shape_factor), 0.)
    sim.set_phi(phi)
    initialize_particles(sim, cfg, phi, eta >= 0, rough=True)
    sim.add(vls.bc.Potential(x="periodic", y_high="dirichlet", object_value=wall, object_on_y_low=True))
    sim.set_poisson_solver(vls.Poisson1stOrder(max_iter=5000, omega=1.5))
    evolve(sim, cfg, ["ni", "ne", "phi"])


if __name__ == "__main__":
    cfg = parse_config(
        SheathConfig(nx=50, ny=100, nvx=50, nvy=50, eps_wall=1000.,
                     out_dir="data/sheath_rough_wall"),
        SheathConfig(eps_wall=1000., nx=32, ny=32, nvx=16, nvy=16, total_steps=20, diag_steps=10,
                     out_dir="data/ci/sheath_rough_wall"),
    )
    with vls.session():
        run(cfg)
