import argparse
from pathlib import Path
import sys

import numpy as np
import vlasolver as vls
from vlasolver import bc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sheath_common import initialize_particles
from sheath_kinetic.config import SheathConfig


def run(cfg):
    grid = vls.Grid(n=(cfg.nx, cfg.ny, cfg.nvx, cfg.nvy), ngc=cfg.ngc,
                    origin=(0.0, 0.0), size=(cfg.Lx, cfg.Ly),
                    boundary_conditions={"x": "periodic", "y_high": "dirichlet"})
    g = cfg.ngc
    x, y = grid.centers()
    spacing = 0.24 * cfg.Lx
    spikes = 0.13 * cfg.Lx + np.arange(4) * spacing
    # First matching spike, falling back to the last in the outer ghost columns.
    xc = np.select([abs(x - c) <= spacing / 2 for c in spikes], spikes, default=spikes[-1])
    eta = (x - xc)**2 + y**2 - (0.06 * cfg.Lx)**2
    wall = -4.
    surface = vls.ImmersedObject(eta, bc.Dirichlet(wall), bc.Absorbing())
    ve, vi = cfg.v_th_e, cfg.v_th_i
    sim = vls.Simulation(grid, electrons="kinetic", objects=[surface], species=[
        vls.Species("e", cfg.me, -1.0, cfg.Te, (-4 * ve, -5 * ve), (8 * ve, 10 * ve)),
        vls.Species("i", cfg.mi, 1.0, cfg.Ti, (-4 * vi, -15 * vi), (8 * vi, 16 * vi)),
    ])
    sim.set_permittivity(plus=np.full(grid.shape[:2], cfg.eps_plasma),
                         minus=np.full(grid.shape[:2], cfg.eps_wall))
    sim.dt = cfg.dt
    phi = np.zeros_like(eta)
    phi[g:-g, g:-g] = np.where(eta[g:-g, g:-g] > 0, wall * np.exp(-y[:, g:-g] / cfg.shape_factor), 0.)
    sim.set_potential(phi)
    initialize_particles(sim, cfg, phi, eta >= 0, rough=True)
    sim.set_poisson_solver(vls.Poisson1stOrder(max_iter=5000, omega=1.5))
    sim.add_diagnostic(vls.Diagnostic(
        fields=["ni", "ne", "phi"], period=cfg.diag_steps, path=cfg.out_dir, attrs=cfg,
    ))
    sim.initialize()
    sim.run(cfg.total_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ci", action="store_true", help="use the small regression case")
    default = SheathConfig(nx=50, ny=100, nvx=50, nvy=50, eps_wall=1000.,
                     out_dir="data/sheath_rough_wall")
    toy = SheathConfig(eps_wall=1000., nx=32, ny=32, nvx=16, nvy=16, total_steps=20, diag_steps=10,
                     out_dir="data/ci/sheath_rough_wall")
    with vls.session():
        run(toy if parser.parse_args().ci else default)
