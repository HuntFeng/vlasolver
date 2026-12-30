"""Two kinetic species incident on a charging dielectric wall."""

import sys

import numpy as np

import vlasolver as vls
from vlasolver import bc

from config import Config, parse_config


def electron_ic(vx, vy, phi, cfg):
    drop = phi - cfg.phi_w
    cutoff = np.sqrt(2 * np.maximum(drop, 0.0) / cfg.me)
    variance = cfg.v_th_e**2
    f = np.exp(-(vx**2 + vy**2) / (2 * variance) + phi) / (2 * np.pi * variance)
    return np.where((drop >= 0.0) & (vy <= cutoff), f, 0.0)


def ion_ic(vx, vy, phi, cfg):
    cutoff = -np.sqrt(2 * np.abs(phi) / cfg.mi)
    upstream_speed = np.sqrt(np.maximum(vy**2 - cutoff**2, 0.0))
    variance = cfg.v_th_i**2
    f = np.exp(-(vx**2 + (upstream_speed - cfg.u0) ** 2) / (2 * variance)) / (
        2 * np.pi * variance
    )
    return np.where(vy <= cutoff, f, 0.0)


def initialize_particles(sim, cfg, phi, plasma):
    g = cfg.ngc
    sim.add(bc.ZeroInflow("y_low"))
    for index, distribution in enumerate((electron_ic, ion_ic)):
        vx, vy = sim.grid.velocity_centers(sim.species[index])
        f = np.zeros(sim.distribution_shape)
        # The top reservoir is filled by the first boundary pass.
        potential = phi[..., :-g, None, None]
        f[:, :-g, g:-g, g:-g] = np.where(
            plasma[..., :-g, None, None], distribution(vx, vy, potential, cfg), 0.0
        )
        sim.set_f(index, f)
        top = np.zeros_like(f[:, -g:])
        top[:, :, g:-g, g:-g] = distribution(vx, vy, 0.0, cfg)
        sim.add(bc.PrescribedInflow("y_high", species=index, f=top))
        if index == 0:
            sim.add(bc.ElectronInflowScale("y_high", electron=0, ion=1))
    sim.add(bc.Periodic(axis=0))


def run(cfg: Config):
    grid = vls.Grid(
        n=(cfg.nx, cfg.ny),
        ngc=cfg.ngc,
        origin=(0.0, 0.0),
        size=(cfg.Lx, cfg.Ly),
        boundary_conditions={"x": "periodic", "y_high": "dirichlet"},
    )
    _, y = grid.centers()
    eta = y - cfg.y_wall
    phi = cfg.phi_w * np.exp(-np.maximum(eta, 0.0) / cfg.shape_factor)
    surface = vls.ImmersedObject(
        eta,
        bc.Dielectric(cfg.eps_wall, bc.UniformCharge(cfg.phi_w / cfg.shape_factor)),
        bc.Absorbing(),
    )

    def velocity(bounds):
        origin, size = bounds
        return vls.VelocityGrid(n=(cfg.nvx, cfg.nvy), origin=origin, size=size)

    sim = vls.Simulation(
        grid,
        electrons="kinetic",
        objects=[surface],
        species=[
            vls.Species("e", cfg.me, -1.0, cfg.Te, velocity(cfg.electron_grid)),
            vls.Species("i", cfg.mi, 1.0, cfg.Ti, velocity(cfg.ion_grid)),
        ],
    )
    sim.set_permittivity(
        plus=np.full(grid.shape, cfg.eps_plasma),
        minus=np.full(grid.shape, cfg.eps_wall),
    )
    sim.dt = cfg.dt
    sim.set_potential(np.broadcast_to(phi, grid.shape).copy())
    initialize_particles(sim, cfg, phi, eta >= 0)
    sim.set_poisson_solver(vls.Poisson1stOrder(tol=1e-6, max_iter=100_000, omega=0.5))

    def report(sim):
        print(
            f"step {sim.step_index} t={sim.time:.3f} sigma={sim.get_surface_charge(surface):.4e}",
            file=sys.stderr,
            flush=True,
        )

    sim.add_diagnostic(
        vls.Diagnostic(
            format="h5",
            fields=["ne", "ni", "phi"],
            period=cfg.diag_steps,
            path=cfg.out_dir,
            attrs=cfg,
        )
    )
    sim.add_diagnostic(report, period=cfg.diag_steps, final=True)
    sim.initialize()
    sim.run(cfg.total_steps)


if __name__ == "__main__":
    config = parse_config()
    with vls.session():
        run(config)
