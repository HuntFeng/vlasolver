from dataclasses import replace
from pathlib import Path

import numpy as np
import vlasolver as vls
from vlasolver import bc


def distribution(p, x, y, vx, vy, phi, wall, radius):
    """OML phase space density on unbound orbits connected to the reservoir."""
    r = np.sqrt(x * x + y * y)
    vr = (x * vx + y * vy) / r
    vt = (x * vy - y * vx) / r
    energy = 0.5 * p.m * (vx * vx + vy * vy) + p.q * phi
    barrier = 0.5 * p.m * vt**2 * (r / radius) ** 2 + p.q * wall
    allowed = (energy >= 0) & ((vr < 0) | (energy < barrier))
    return np.where(allowed, p.m / (2 * np.pi * p.T) * np.exp(-energy / p.T), 0.0)


def initialize_particles(sim, x, y, phi, eta, wall, radius):
    g = sim.grid.ngc
    nx, _ = sim.grid.n
    x, y = np.broadcast_arrays(x, y)
    for sp, p in enumerate(sim.species):
        vx, vy = sim.grid.velocity_centers(p)
        dvx, dvy = p.velocity.widths

        def sample(region, u, v):
            coords = [a[region][..., None, None] for a in (x, y, phi)]
            return distribution(p, coords[0], coords[1], u, v, coords[2], wall, radius)

        # Average 4x4 velocity samples per cell, one spatial row at a time.
        f = np.zeros(sim.distribution_shape)
        offsets = (np.arange(4) + 0.5) / 4 - 0.5
        for i in range(g, g + nx):
            region = (i, slice(g, -g))
            row = f[i, g:-g, g:-g, g:-g]
            for a in offsets:
                for b in offsets:
                    row += sample(region, vx + a * dvx, vy + b * dvy)
            row *= (eta[region] > 0)[:, None, None] / 16
        sim.set_f(sp, f)


def bound_density(sim):
    """Integrate negative-energy ions in interior plasma cells only."""
    g = sim.grid.ngc
    p = sim.species[1]
    vx, vy = sim.grid.velocity_centers(p)
    kinetic = 0.5 * p.m * (vx**2 + vy**2)
    dv = np.prod(p.velocity.widths)
    phi = sim.get_phi()
    f = sim.get_f(1)[g:-g, g:-g, g:-g, g:-g]
    bound = kinetic + p.q * phi[g:-g, g:-g, None, None] < 0
    density = np.zeros_like(phi)
    density[g:-g, g:-g] = np.sum(f, axis=(-2, -1), where=bound) * dv
    density[sim.get_eta() < 0] = 0.0
    return density


def run(cfg):
    profile = Path(__file__).with_name("oml_init.csv")
    r, potential, slope = np.loadtxt(profile, delimiter=",", skiprows=1, unpack=True)
    if len(r) < 2 or not np.isclose(r[0], cfg.radius) or np.any(np.diff(r) <= 0):
        raise ValueError("OML radii must increase from the cylinder surface")

    def potential_at(x, y):
        return np.interp(np.sqrt(x * x + y * y), r, potential, right=0.0)

    grid = vls.Grid(
        n=cfg.n[:2],
        ngc=cfg.ngc,
        origin=(0.0, 0.0),
        size=(cfg.Lx, cfg.Ly),
        boundary_conditions={
            "x_low": "symmetric",
            "y_low": "symmetric",
            "x_high": bc.Dirichlet(potential_at),
            "y_high": bc.Dirichlet(potential_at),
        },
    )
    species = []
    for name, m, q, temp in [
        ("e", 1.0, -1.0, 1.0),
        ("i", cfg.mass_ratio, 1.0, cfg.temperature_ratio),
    ]:
        vmax = 6 * np.sqrt(temp / m)
        p = vls.Species(
            name,
            m,
            q,
            temp,
            vls.VelocityGrid(
                n=cfg.n[2:], origin=(-vmax, -vmax), size=(2 * vmax, 2 * vmax)
            ),
        )

        def inflow(x, y, vx, vy, particle=p):
            return distribution(
                particle, x, y, vx, vy, potential_at(x, y), potential[0], cfg.radius
            )

        species.append(
            replace(
                p,
                boundary_conditions={
                    "x_low": "reflecting",
                    "y_low": "reflecting",
                    "x_high": bc.Injecting(inflow),
                    "y_high": bc.Injecting(inflow),
                },
            )
        )
    x, y = grid.centers()
    eta = x * x + y * y - cfg.radius**2
    dust = vls.ImmersedObject(
        eta, bc.Dielectric(5.0, bc.LocalCharge(-slope[0])), bc.Absorbing()
    )
    sim = vls.Simulation(grid, species, objects=[dust])
    phi = potential_at(x, y)
    sim.set_potential(phi)
    initialize_particles(sim, x, y, phi, eta, potential[0], cfg.radius)
    sim.set_poisson_solver(vls.Poisson2ndOrder())
    sim.dt = cfg.dt
    sim.add_diagnostic(
        vls.Diagnostic(
            format="h5",
            fields=["ni", "ne", "phi"],
            derived={"ni_bound": bound_density},
            period=cfg.diag_steps,
            path=cfg.out_dir,
            attrs=cfg,
        )
    )
    sim.initialize()
    sim.run(cfg.total_steps)


if __name__ == "__main__":
    from config import parse_config

    config = parse_config()
    with vls.session():
        run(config)
