"""Two kinetic species incident on a charging dielectric wall."""

import sys

import numpy as np

import vlasolver as vls
from vlasolver import bc
from vlasolver.io import HDF5Writer

from config import Config, parse_config


def velocity_centers(species, cfg):
    dvx = species.v_size[0] / cfg.nvx
    dvy = species.v_size[1] / cfg.nvy
    vx = species.v_origin[0] + np.arange(cfg.nvx) * dvx + dvx / 2
    vy = species.v_origin[1] + np.arange(cfg.nvy) * dvy + dvy / 2
    return vx[:, None], vy


def electron_ic(vx, vy, phi, cfg):
    cutoff = np.sqrt(2 * (phi - cfg.phi_w) / cfg.me)
    variance = cfg.v_th_e**2
    f = np.exp(-(vx**2 + vy**2) / (2 * variance) + phi) / (2 * np.pi * variance)
    return np.where(vy <= cutoff, f, 0.0)


def ion_ic(vx, vy, phi, cfg):
    cutoff = -np.sqrt(2 * np.abs(phi) / cfg.mi)
    upstream_speed = np.sqrt(np.maximum(vy**2 - cutoff**2, 0.0))
    variance = cfg.v_th_i**2
    f = np.exp(-(vx**2 + (upstream_speed - cfg.u0)**2) / (2 * variance)) / (2 * np.pi * variance)
    return np.where(vy <= cutoff, f, 0.0)


def initialize_particles(sim, cfg, eta, phi):
    g = cfg.ngc
    sim.add(bc.ZeroInflow("y_low"))
    sim.add(bc.AbsorbingWall())
    for index, distribution in enumerate((electron_ic, ion_ic)):
        vx, vy = velocity_centers(sim.species[index], cfg)
        # The initial state is uniform in x. Leave velocity ghosts and the
        # top slab empty until the particle boundary conditions are applied.
        f = np.zeros(sim.grid.shape)
        plasma = eta[:-g] >= 0
        f[:, :-g, g:-g, g:-g] = np.where(
            plasma[:, None, None], distribution(vx, vy, phi[:-g, None, None], cfg), 0.0
        )
        sim.set_f(index, f)

        # The reservoir uses the same distribution at zero potential.
        top = np.zeros_like(f[:, -g:])
        top[:, :, g:-g, g:-g] = distribution(vx, vy, 0.0, cfg)
        sim.add(bc.PrescribedInflow("y_high", species=index, f=top))
        if index == 0:
            sim.add(bc.ElectronInflowScale("y_high", electron=0, ion=1))
    sim.add(bc.Periodic(axis=0))  # Wrap corners last.


def run(cfg: Config):
    grid = vls.Grid(n=(cfg.nx, cfg.ny, cfg.nvx, cfg.nvy), ngc=cfg.ngc,
                    origin=(0.0, 0.0), size=(cfg.Lx, cfg.Ly))
    ve, vi = cfg.v_th_e, cfg.v_th_i
    sim = vls.Simulation(grid, electrons="kinetic", species=[
        vls.Species("e", cfg.me, -1.0, cfg.Te, (-4 * ve, -5 * ve), (8 * ve, 10 * ve)),
        vls.Species("i", cfg.mi, 1.0, cfg.Ti, (-4 * vi, -15 * vi), (8 * vi, 16 * vi)),
    ])
    sim.dt = cfg.dt
    y = (np.arange(grid.shape[1]) - cfg.ngc) * grid.dy + grid.dy / 2
    eta = y - cfg.y_wall
    phi = cfg.phi_w * np.exp(-np.maximum(eta, 0.0) / cfg.shape_factor)
    sim.set_eta(np.broadcast_to(eta, grid.shape[:2]).copy())
    sim.set_eps(plus=cfg.eps_plasma, minus=cfg.eps_wall)
    sim.set_phi(np.broadcast_to(phi, grid.shape[:2]).copy())
    initialize_particles(sim, cfg, eta, phi)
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
