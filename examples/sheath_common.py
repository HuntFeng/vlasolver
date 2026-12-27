"""Kinetic electrons and Bohm ions for the planar and rough sheaths."""

import numpy as np
import vlasolver as vls
from vlasolver import bc

from common import velocity_centers


def electron_ic(vx, vy, phi, cfg, wall=None):
    drop = phi - (cfg.phi_w if wall is None else wall)
    cutoff = np.sqrt(2 * np.maximum(drop, 0.) / cfg.me)
    variance = cfg.v_th_e**2
    f = np.exp(-(vx**2 + vy**2) / (2 * variance) + phi) / (2 * np.pi * variance)
    return np.where((drop >= 0.) & (vy <= cutoff), f, 0.0)


def ion_ic(vx, vy, phi, cfg):
    cutoff = -np.sqrt(2 * np.abs(phi) / cfg.mi)
    upstream_speed = np.sqrt(np.maximum(vy**2 - cutoff**2, 0.0))
    variance = cfg.v_th_i**2
    f = np.exp(-(vx**2 + (upstream_speed - cfg.u0)**2) / (2 * variance)) / (2 * np.pi * variance)
    return np.where(vy <= cutoff, f, 0.0)


def simulation(cfg):
    grid = vls.Grid(n=(cfg.nx, cfg.ny, cfg.nvx, cfg.nvy), ngc=cfg.ngc,
                    origin=(0.0, 0.0), size=(cfg.Lx, cfg.Ly))
    ve, vi = cfg.v_th_e, cfg.v_th_i
    sim = vls.Simulation(grid, electrons="kinetic", species=[
        vls.Species("e", cfg.me, -1.0, cfg.Te, (-4 * ve, -5 * ve), (8 * ve, 10 * ve)),
        vls.Species("i", cfg.mi, 1.0, cfg.Ti, (-4 * vi, -15 * vi), (8 * vi, 16 * vi)),
    ])
    sim.set_eps(plus=cfg.eps_plasma, minus=cfg.eps_wall)
    sim.dt = cfg.dt
    return sim


def initialize_particles(sim, cfg, phi, plasma, *, absorbing=True, rough=False):
    g = cfg.ngc
    sim.add(bc.ZeroInflow("y_low"))
    if absorbing:
        sim.add(bc.AbsorbingWall())
    for index, distribution in enumerate((electron_ic, ion_ic)):
        vx, vy = velocity_centers(sim.species[index], cfg.nvx, cfg.nvy)
        f = np.zeros(sim.grid.shape)
        # The top reservoir is filled by the first boundary pass.
        potential = phi[..., :-g, None, None]
        options = {"wall": phi[:, g, None, None, None]} if rough and index == 0 else {}
        f[:, :-g, g:-g, g:-g] = np.where(
            plasma[..., :-g, None, None], distribution(vx, vy, potential, cfg, **options), 0.
        )
        sim.set_f(index, f)
        top = np.zeros_like(f[:, -g:])
        # For a rough wall the cutoff is evaluated on device at every substep.
        if rough and index == 0:
            options = {"wall": -np.inf}
        top[:, :, g:-g, g:-g] = distribution(vx, vy, 0., cfg, **options)
        sim.add(bc.PrescribedInflow("y_high", species=index, f=top))
        if index == 0:
            sim.add(bc.ElectronInflowScale("y_high", electron=0, ion=1, wall_cutoff=rough))
    sim.add(bc.Periodic(axis=0))
