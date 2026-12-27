import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import vlasolver as vls
from vlasolver import bc

RADIUS = 1.


def distribution(p, x, y, vx, vy, phi, wall):
    """OML phase space density on unbound orbits connected to the reservoir."""
    r = np.sqrt(x*x + y*y)
    vr = (x*vx + y*vy) / r
    vt = (x*vy - y*vx) / r
    energy = 0.5 * p.m * (vx*vx + vy*vy) + p.q * phi
    barrier = 0.5 * p.m * vt**2 * (r / RADIUS)**2 + p.q * wall
    allowed = (energy >= 0) & ((vr < 0) | (energy < barrier))
    return np.where(allowed, p.m / (2 * np.pi * p.T) * np.exp(-energy / p.T), 0.)


def initialize_particles(sim, x, y, phi, eta, wall):
    g = sim.grid.ngc
    nx, _, nvx, nvy = sim.grid.n
    x, y = np.broadcast_arrays(x, y)
    for sp, p in enumerate(sim.species):
        vx, vy = sim.grid.velocity_centers(p)
        dvx, dvy = p.v_size[0] / nvx, p.v_size[1] / nvy

        def sample(region, u, v):
            coords = [a[region][..., None, None] for a in (x, y, phi)]
            return distribution(p, coords[0], coords[1], u, v, coords[2], wall)

        # Average 4x4 velocity samples per cell, one spatial row at a time.
        f = np.zeros(sim.grid.shape)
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
    dv = p.v_size[0] / vx.size * p.v_size[1] / vy.size
    phi = sim.get_phi()
    f = sim.get_f(1)[g:-g, g:-g, g:-g, g:-g]
    bound = kinetic + p.q * phi[g:-g, g:-g, None, None] < 0
    density = np.zeros_like(phi)
    density[g:-g, g:-g] = np.sum(f, axis=(-2, -1), where=bound) * dv
    density[sim.get_eta() < 0] = 0.
    return density


def run(ci):
    if ci:
        n = (32, 32, 16, 16)
        total_steps, diag_steps = 4, 2
        path = "data/ci/sheath_oml"
    else:
        n = (64, 64, 64, 64)
        total_steps, diag_steps = 2000, 20
        path = "data/sheath_oml"
    profile = Path(__file__).with_name("oml_init.csv")
    r, potential, slope = np.loadtxt(profile, delimiter=",", skiprows=1, unpack=True)
    if len(r) < 2 or not np.isclose(r[0], RADIUS) or np.any(np.diff(r) <= 0):
        raise ValueError("OML radii must increase from the cylinder surface")

    def potential_at(x, y):
        return np.interp(np.sqrt(x*x + y*y), r, potential, right=0.)

    grid = vls.Grid(n=n, ngc=3, origin=(0., 0.), size=(20., 20.), boundary_conditions={
        "x_low": "symmetric", "y_low": "symmetric",
        "x_high": bc.Dirichlet(potential_at), "y_high": bc.Dirichlet(potential_at),
    })
    species = []
    for name, m, q in [("e", 1., -1.), ("i", 100., 1.)]:
        vmax = 6 * np.sqrt(1 / m)
        p = vls.Species(name, m, q, 1., (-vmax, -vmax), (2*vmax, 2*vmax))
        def inflow(x, y, vx, vy, particle=p):
            return distribution(particle, x, y, vx, vy, potential_at(x, y), potential[0])
        species.append(replace(p, boundary_conditions={
            "x_low": "reflecting", "y_low": "reflecting",
            "x_high": bc.Injecting(inflow), "y_high": bc.Injecting(inflow),
        }))
    x, y = grid.centers()
    eta = x*x + y*y - RADIUS**2
    dust = vls.ImmersedObject(eta, bc.Dielectric(5., bc.LocalCharge(-slope[0])), bc.Absorbing())
    sim = vls.Simulation(grid, species, objects=[dust])
    phi = potential_at(x, y)
    sim.set_potential(phi)
    initialize_particles(sim, x, y, phi, eta, potential[0])
    sim.set_poisson_solver(vls.Poisson2ndOrder())
    sim.dt = 0.05
    sim.add_diagnostic(vls.Diagnostic(
        fields=["ni", "ne", "phi"], derived={"ni_bound": bound_density},
        period=diag_steps, path=path,
        attrs=dict(out_dir=path, Lx=grid.size[0], Ly=grid.size[1],
                   total_steps=total_steps, diag_steps=diag_steps),
    ))
    sim.initialize()
    sim.run(total_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ci", action="store_true", help="use the small regression case")
    args = parser.parse_args()
    with vls.session():
        run(args.ci)
