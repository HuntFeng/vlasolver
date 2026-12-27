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
    grid = vls.Grid(n=n, ngc=3, origin=(0., 0.), size=(1., 0.5),
                    boundary_conditions={"x_low": "dirichlet", "x_high": "neumann", "y": "neumann"})

    def reservoir(x, y, vx, vy):
        return np.exp(-(vx - 5)**2) * np.exp(-vy**2)

    ion = vls.Species("i", 1., 1., 1., (-5., -7.), (20., 14.), boundary_conditions={
        "x_low": bc.Injecting(reservoir), "x_high": "absorbing", "y": "reflecting",
    })
    wall = vls.ImmersedObject(cylinder, bc.Dirichlet(-20 / 0.3), bc.Absorbing())
    sim = vls.Simulation(grid, [ion], electrons="boltzmann", objects=[wall])
    sim.set_permittivity(plus=np.ones(grid.shape[:2]), minus=np.full(grid.shape[:2], 1000.))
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
