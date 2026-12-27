import argparse

import numpy as np
import vlasolver as vls
from vlasolver import bc


def cylinder(x, y):
    return (x - 0.375)**2 + y**2 - 0.125**2


def run(ci):
    if ci:
        n = (32, 16, 16, 16)
        total_steps, diag_steps = 20, 10
        path = "data/ci/cylinder"
    else:
        n = (160, 50, 120, 50)
        total_steps, diag_steps = 300, 3
        path = "data/cylinder"
    grid = vls.Grid(n=n, ngc=3, origin=(0., 0.), size=(1., 0.5))
    ion = vls.Species("i", 1., 1., 1., (-5., -7.), (20., 14.))
    sim = vls.Simulation(grid, [ion], electrons="boltzmann")
    g = grid.ngc
    surface = cylinder(*grid.centers())
    sim.set_surface(surface)
    sim.set_permittivity(plus=np.ones_like(surface), minus=np.full_like(surface, 1000.))
    vx, vy = grid.velocity_centers(ion)
    left = np.zeros((g, *grid.shape[1:]))
    left[:, :, g:-g, g:-g] = np.where(vx > 0, np.exp(-(vx - 5)**2) * np.exp(-vy**2), 0.)
    sim.add(bc.PrescribedInflow("x_low", 0, left))
    sim.add(bc.ZeroInflow("x_high"))
    sim.add(bc.ReflectingY())
    sim.add(bc.Potential(x_low="dirichlet", object_value=-20 / 0.3))
    sim.set_poisson_solver(vls.Poisson1stOrder())
    sim.dt = 5e-4
    sim.add_diagnostic(vls.Diagnostic(
        fields=["ni", "phi", "Ex"],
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
