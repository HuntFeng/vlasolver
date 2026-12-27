"""Two kinetic species incident on a charging dielectric wall."""

from pathlib import Path
import sys

import numpy as np

import vlasolver as vls
from vlasolver import bc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sheath_kinetic.config import Config, parse_config
from sheath_common import initialize_particles


def run(cfg: Config):
    grid = vls.Grid(n=(cfg.nx, cfg.ny, cfg.nvx, cfg.nvy), ngc=cfg.ngc,
                    origin=(0.0, 0.0), size=(cfg.Lx, cfg.Ly),
                    boundary_conditions={"x": "periodic", "y_high": "dirichlet"})
    _, y = grid.centers()
    eta = y - cfg.y_wall
    phi = cfg.phi_w * np.exp(-np.maximum(eta, 0.0) / cfg.shape_factor)
    surface = vls.ImmersedObject(
        eta, bc.Dielectric(cfg.eps_wall, bc.UniformCharge(cfg.phi_w / cfg.shape_factor)), bc.Absorbing()
    )
    ve, vi = cfg.v_th_e, cfg.v_th_i
    sim = vls.Simulation(grid, electrons="kinetic", objects=[surface], species=[
        vls.Species("e", cfg.me, -1.0, cfg.Te, (-4 * ve, -5 * ve), (8 * ve, 10 * ve)),
        vls.Species("i", cfg.mi, 1.0, cfg.Ti, (-4 * vi, -15 * vi), (8 * vi, 16 * vi)),
    ])
    sim.set_permittivity(plus=np.full(grid.shape[:2], cfg.eps_plasma),
                         minus=np.full(grid.shape[:2], cfg.eps_wall))
    sim.dt = cfg.dt
    sim.set_potential(np.broadcast_to(phi, grid.shape[:2]).copy())
    initialize_particles(sim, cfg, phi, eta >= 0)
    sim.set_poisson_solver(vls.Poisson1stOrder(tol=1e-6, max_iter=100_000, omega=0.5))

    def report(sim):
        print(f"step {sim.step_index} t={sim.time:.3f} sigma={sim.get_surface_charge(surface):.4e}", file=sys.stderr, flush=True)

    sim.add_diagnostic(vls.Diagnostic(
        fields=["ne", "ni", "phi"], period=cfg.diag_steps, path=cfg.out_dir, attrs=cfg,
    ))
    sim.add_diagnostic(report, period=cfg.diag_steps, final=True)
    sim.initialize()
    sim.run(cfg.total_steps)


if __name__ == "__main__":
    config = parse_config()
    with vls.session():
        run(config)
