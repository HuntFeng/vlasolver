import argparse

import numpy as np
import vlasolver as vls
from vlasolver import bc


def star(x, y):
    radius = np.sqrt((x - 0.5)**2 + (y - 0.5)**2)
    angle = np.arctan2(y - 0.5, x - 0.5)
    return radius - (0.15 + 0.04 * np.sin(4 * angle))


def run(ci):
    if ci:
        n = (32, 32, 16, 16)
        total_steps, diag_steps = 4, 2
        path = "data/ci/star"
    else:
        n = (128, 128, 120, 50)
        total_steps, diag_steps = 1000, 10
        path = "data/star"
    grid = vls.Grid(n=n, ngc=3, origin=(0., 0.), size=(1., 1.))
    ion = vls.Species("i", 1., 1., 1., (-5., -7.), (20., 14.))
    sim = vls.Simulation(grid, [ion], electrons="boltzmann")
    g = grid.ngc
    surface = star(*grid.centers())
    sim.set_surface(surface)
    sim.set_permittivity(plus=np.ones_like(surface), minus=np.full_like(surface, 1000.))
    vx, vy = grid.velocity_centers(ion)
    left = np.zeros((g, *grid.shape[1:]))
    left[:, :, g:-g, g:-g] = np.where(vx > 0, 0.2 * np.exp(-(vx - 5)**2) * np.exp(-vy**2), 0.)
    sim.add(bc.PrescribedInflow("x_low", 0, left))
    sim.add(bc.ZeroInflow("x_high"))
    sim.add(bc.ReflectingY())
    sim.add(bc.Potential(x_low="dirichlet", object_value=-10 / 0.3))
    sim.set_poisson_solver(vls.Poisson2ndOrder())
    sim.dt = 5e-4
    sim.add_diagnostic(vls.Diagnostic(
        fields=["ni", "phi", "Ex", "Ey"],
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
