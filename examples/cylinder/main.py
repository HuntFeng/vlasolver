import numpy as np
import vlasolver as vls
from vlasolver import bc

from config import cylinder, parse_config


def run(cfg):
    grid = vls.Grid(
        n=cfg.n[:2],
        ngc=cfg.ngc,
        origin=(0.0, 0.0),
        size=(cfg.Lx, cfg.Ly),
        boundary_conditions={"x_low": "dirichlet", "x_high": "neumann", "y": "neumann"},
    )

    def reservoir(x, y, vx, vy):
        return np.exp(-((vx - 5) ** 2)) * np.exp(-(vy**2))

    ion = vls.Species(
        "i",
        1.0,
        1.0,
        1.0,
        vls.VelocityGrid(n=cfg.n[2:], origin=(-5.0, -7.0), size=(20.0, 14.0)),
        boundary_conditions={
            "x_low": bc.Injecting(reservoir),
            "x_high": "absorbing",
            "y": "reflecting",
        },
    )
    wall = vls.ImmersedObject(cylinder, bc.Dirichlet(-20 / 0.3), bc.Absorbing())
    sim = vls.Simulation(grid, [ion], electrons="boltzmann", objects=[wall])
    sim.set_permittivity(plus=np.ones(grid.shape), minus=np.full(grid.shape, 1000.0))
    sim.set_poisson_solver(vls.Poisson1stOrder())
    sim.dt = cfg.dt
    sim.add_diagnostic(
        vls.Diagnostic(
            format="h5",
            fields=["ni", "phi", "Ex"],
            period=cfg.diag_steps,
            path=cfg.out_dir,
            attrs=cfg,
        )
    )
    sim.initialize()
    sim.run(cfg.total_steps)


if __name__ == "__main__":
    config = parse_config()
    with vls.session():
        run(config)
