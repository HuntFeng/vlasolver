import numpy as np
import vlasolver as vls
from vlasolver import bc

from config import star, parse_config


def run(cfg):
    grid = vls.Grid(n=cfg.n[:2], ngc=cfg.ngc, origin=(0.0, 0.0), size=(cfg.Lx, cfg.Ly))
    ion = vls.Species(
        "i",
        1.0,
        1.0,
        1.0,
        vls.VelocityGrid(n=cfg.n[2:], origin=(-5.0, -7.0), size=(20.0, 14.0)),
    )
    sim = vls.Simulation(grid, [ion], electrons="boltzmann")
    g = grid.ngc
    surface = star(*grid.centers())
    sim.set_surface(surface)
    sim.set_permittivity(
        plus=np.ones_like(surface), minus=np.full_like(surface, 1000.0)
    )
    vx, vy = grid.velocity_centers(ion)
    left = np.zeros((g, *sim.distribution_shape[1:]))
    left[:, :, g:-g, g:-g] = np.where(
        vx > 0, 0.2 * np.exp(-((vx - 5) ** 2)) * np.exp(-(vy**2)), 0.0
    )
    sim.add(bc.PrescribedInflow("x_low", 0, left))
    sim.add(bc.ZeroInflow("x_high"))
    sim.add(bc.ReflectingY())
    sim.add(bc.Potential(x_low="dirichlet", object_value=-10 / 0.3))
    sim.set_poisson_solver(vls.Poisson2ndOrder())
    sim.dt = cfg.dt
    sim.add_diagnostic(
        vls.Diagnostic(
            format="h5",
            fields=["ni", "phi", "Ex", "Ey"],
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
