from pathlib import Path
import sys

import numpy as np
import vlasolver as vls

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import Config, centers, evolve, parse_config, velocity_centers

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


def initialize_particles(sim, cfg, x, y, phi, eta, wall):
    g = cfg.ngc
    x, y = np.broadcast_arrays(x, y)
    for sp, p in enumerate(sim.species):
        vx, vy = velocity_centers(p, cfg.nvx, cfg.nvy)
        dvx, dvy = p.v_size[0] / cfg.nvx, p.v_size[1] / cfg.nvy

        def sample(region, u, v):
            coords = [a[region][..., None, None] for a in (x, y, phi)]
            return distribution(p, coords[0], coords[1], u, v, coords[2], wall)

        # Average 4x4 velocity samples per cell, one spatial row at a time.
        f = np.zeros(sim.grid.shape)
        offsets = (np.arange(4) + 0.5) / 4 - 0.5
        for i in range(g, g + cfg.nx):
            region = (i, slice(g, -g))
            row = f[i, g:-g, g:-g, g:-g]
            for a in offsets:
                for b in offsets:
                    row += sample(region, vx + a * dvx, vy + b * dvy)
            row *= (eta[region] > 0)[:, None, None] / 16
        sim.set_f(sp, f)
        sim.add(vls.bc.QuarterDomain(sp, right=sample(np.s_[-g:, :], vx, vy),
                                    top=sample(np.s_[:, -g:], vx, vy)))


def bound_density(sim):
    """Integrate negative-energy ions in interior plasma cells only."""
    g = sim.grid.ngc
    p = sim.species[1]
    vx, vy = velocity_centers(p, *sim.grid.n[2:])
    kinetic = 0.5 * p.m * (vx**2 + vy**2)
    dv = p.v_size[0] / len(vx) * p.v_size[1] / len(vy)
    phi = sim.get_phi()
    f = sim.get_f(1)[g:-g, g:-g, g:-g, g:-g]
    bound = kinetic + p.q * phi[g:-g, g:-g, None, None] < 0
    density = np.zeros_like(phi)
    density[g:-g, g:-g] = np.sum(f, axis=(-2, -1), where=bound) * dv
    density[sim.get_eta() < 0] = 0.
    return density


def run(cfg):
    grid = cfg.grid()
    species = []
    for name, m, q in [("e", 1., -1.), ("i", 100., 1.)]:
        vmax = 6 * np.sqrt(1 / m)
        species.append(vls.Species(name, m, q, 1., (-vmax, -vmax), (2*vmax, 2*vmax)))
    sim = vls.Simulation(grid, species)
    x, y = centers(grid, cfg.ngc)
    eta = x*x + y*y - RADIUS**2
    sim.set_eta(eta)
    sim.set_eps(plus=1., minus=5.)
    profile = Path(__file__).with_name("oml_init.csv")
    r, potential, slope = np.loadtxt(profile, delimiter=",", skiprows=1, unpack=True)
    if len(r) < 2 or not np.isclose(r[0], RADIUS) or np.any(np.diff(r) <= 0):
        raise ValueError("OML radii must increase from the cylinder surface")
    phi = np.interp(np.sqrt(x*x + y*y), r, potential, right=0.)
    sim.set_phi(phi)
    sim.add(vls.bc.AbsorbingWall())
    initialize_particles(sim, cfg, x, y, phi, eta, potential[0])
    sim.add(vls.CylinderCharge(radius=RADIUS, sigma0=-slope[0], bins=8))
    sim.set_poisson_solver(vls.Poisson2ndOrder())
    evolve(sim, cfg, ["ni", "ne", "phi", "ni_bound"], derived={"ni_bound": bound_density})


if __name__ == "__main__":
    cfg = parse_config(
        Config("data/sheath_oml", 64, 64, 64, 64, 0.05, 2000, 20, 20., 20.),
        Config("data/ci/sheath_oml", 32, 32, 16, 16, 0.05, 4, 2, 20., 20.),
    )
    with vls.session():
        run(cfg)
