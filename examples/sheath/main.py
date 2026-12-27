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
                    origin=(0.0, 0.0), size=(cfg.Lx, cfg.Ly))
    ve, vi = cfg.v_th_e, cfg.v_th_i
    sim = vls.Simulation(grid, electrons="kinetic", species=[
        vls.Species("e", cfg.me, -1.0, cfg.Te, (-4 * ve, -5 * ve), (8 * ve, 10 * ve)),
        vls.Species("i", cfg.mi, 1.0, cfg.Ti, (-4 * vi, -15 * vi), (8 * vi, 16 * vi)),
    ])
    sim.set_permittivity(plus=np.full(grid.shape[:2], cfg.eps_plasma),
                         minus=np.full(grid.shape[:2], cfg.eps_wall))
    sim.dt = cfg.dt
    _, y = grid.centers()
    phi = cfg.phi_w * np.exp(-y / cfg.shape_factor)
    sim.set_surface(np.broadcast_to(y + 1., sim.grid.shape[:2]).copy())
    sim.set_potential(np.broadcast_to(phi, sim.grid.shape[:2]).copy())
    initialize_particles(sim, cfg, phi, np.ones_like(y, dtype=bool), absorbing=False)
    sim.add(bc.Potential(x="periodic", y_low=("dirichlet", cfg.phi_w), y_high="dirichlet"))
    sim.set_poisson_solver(vls.Poisson1stOrder())
    sim.add_diagnostic(vls.Diagnostic(
        fields=["ni", "ne", "phi", "fi", "fe"], period=cfg.diag_steps, path=cfg.out_dir, attrs=cfg,
    ))
    sim.initialize()
    sim.run(cfg.total_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ci", action="store_true", help="use the small regression case")
    default = SheathConfig()
    toy = SheathConfig(nx=8, ny=32, nvx=16, nvy=32, total_steps=20, diag_steps=10, out_dir="data/ci/sheath")
    with vls.session():
        run(toy if parser.parse_args().ci else default)
