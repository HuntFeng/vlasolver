"""Shared setup for the Python examples."""

import argparse
from dataclasses import dataclass

import numpy as np

import vlasolver as vls
from vlasolver import bc
from vlasolver.io import HDF5Writer


@dataclass(frozen=True)
class Config:
    out_dir: str
    nx: int
    ny: int
    nvx: int
    nvy: int
    dt: float
    total_steps: int
    diag_steps: int
    Lx: float
    Ly: float
    ngc: int = 3

    def grid(self):
        return vls.Grid(n=(self.nx, self.ny, self.nvx, self.nvy), ngc=self.ngc,
                        origin=(0., 0.), size=(self.Lx, self.Ly))


def parse_config(default, toy):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ci", action="store_true", help="use the small regression case")
    return toy if parser.parse_args().ci else default


def centers(grid, g):
    x = (np.arange(grid.shape[0]) - g) * grid.dx + grid.dx / 2
    y = (np.arange(grid.shape[1]) - g) * grid.dy + grid.dy / 2
    return x[:, None], y


def velocity_centers(species, nvx, nvy):
    dvx = species.v_size[0] / nvx
    dvy = species.v_size[1] / nvy
    vx = species.v_origin[0] + np.arange(nvx) * dvx + dvx / 2
    vy = species.v_origin[1] + np.arange(nvy) * dvy + dvy / 2
    return vx[:, None], vy


def evolve(sim, cfg, fields, **options):
    sim.dt = cfg.dt
    with HDF5Writer(cfg.out_dir, fields, attrs=cfg, digits=len(str(cfg.total_steps)), **options) as writer:
        sim.add_diagnostic(writer, period=cfg.diag_steps, initial=True, final=True)
        sim.initialize()
        sim.run(cfg.total_steps, finalize_output=True)


def beam(cfg, surface, potential, intensity, solver, fields):
    grid = cfg.grid()
    ion = vls.Species("i", 1., 1., 1., (-5., -7.), (20., 14.))
    sim = vls.Simulation(grid, [ion], electrons="boltzmann")
    g = cfg.ngc
    sim.set_eta(surface(*centers(grid, g)))
    sim.set_eps(plus=1., minus=1000.)
    vx, vy = velocity_centers(ion, cfg.nvx, cfg.nvy)
    left = np.zeros((g, *grid.shape[1:]))
    left[:, :, g:-g, g:-g] = np.where(vx > 0, intensity * np.exp(-(vx - 5)**2) * np.exp(-vy**2), 0.)
    sim.add(bc.PrescribedInflow("x_low", 0, left))
    sim.add(bc.ZeroInflow("x_high"))
    sim.add(bc.ReflectingY())
    sim.add(bc.Potential(x_low="dirichlet", object_value=potential))
    sim.set_poisson_solver(solver)
    evolve(sim, cfg, fields)
