"""Two kinetic species incident on a charging dielectric wall."""

from pathlib import Path
import sys

import numpy as np

import vlasolver as vls
from vlasolver import bc
from vlasolver.io import HDF5Writer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sheath_kinetic.config import Config, parse_config
from sheath_common import initialize_particles, simulation


def run(cfg: Config):
    sim = simulation(cfg)
    grid = sim.grid
    y = (np.arange(grid.shape[1]) - cfg.ngc) * grid.dy + grid.dy / 2
    eta = y - cfg.y_wall
    phi = cfg.phi_w * np.exp(-np.maximum(eta, 0.0) / cfg.shape_factor)
    sim.set_eta(np.broadcast_to(eta, grid.shape[:2]).copy())
    sim.set_phi(np.broadcast_to(phi, grid.shape[:2]).copy())
    initialize_particles(sim, cfg, phi, eta >= 0)
    sim.add(bc.Potential(x="periodic", y_low="neumann", y_high="dirichlet"))
    charge = vls.SurfaceCharge(sigma0=cfg.phi_w / cfg.shape_factor)
    sim.add(charge, deposit_at_solve=True)
    sim.set_poisson_solver(vls.Poisson1stOrder(tol=1e-6, max_iter=100_000, omega=0.5))

    def report(sim):
        print(f"step {sim.step_index} t={sim.time:.3f} sigma={charge.value:.4e}", file=sys.stderr, flush=True)

    with HDF5Writer(cfg.out_dir, ["ne", "ni", "phi"], attrs=cfg, digits=cfg.digits) as writer:
        sim.add_diagnostic(writer, period=cfg.diag_steps, initial=True, final=True)
        sim.add_diagnostic(report, period=cfg.diag_steps, final=True)
        sim.initialize()
        sim.run(cfg.total_steps, finalize_output=True)


if __name__ == "__main__":
    config = parse_config()
    with vls.session():
        run(config)
