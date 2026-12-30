import numpy as np
import vlasolver as vls
from vlasolver import bc

from config import Config, parse_config


def electron_ic(vx, vy, phi, cfg, wall):
    drop = phi - wall
    cutoff = np.sqrt(2 * np.maximum(drop, 0.0) / cfg.me)
    variance = cfg.v_th_e**2
    f = np.exp(-(vx**2 + vy**2) / (2 * variance) + phi) / (2 * np.pi * variance)
    return np.where((drop >= 0.0) & (vy <= cutoff), f, 0.0)


def ion_ic(vx, vy, phi, cfg):
    cutoff = -np.sqrt(2 * np.abs(phi) / cfg.mi)
    upstream_speed = np.sqrt(np.maximum(vy**2 - cutoff**2, 0.0))
    variance = cfg.v_th_i**2
    f = np.exp(-(vx**2 + (upstream_speed - cfg.u0) ** 2) / (2 * variance)) / (
        2 * np.pi * variance
    )
    return np.where(vy <= cutoff, f, 0.0)


def initialize_particles(sim, cfg, phi, plasma):
    g = cfg.ngc
    sim.add(bc.ZeroInflow("y_low"))
    for index, distribution in enumerate((electron_ic, ion_ic)):
        vx, vy = sim.grid.velocity_centers(sim.species[index])
        f = np.zeros(sim.distribution_shape)
        # The top reservoir is filled by the first boundary pass.
        potential = phi[..., :-g, None, None]
        options = {"wall": phi[:, g, None, None, None]} if index == 0 else {}
        f[:, :-g, g:-g, g:-g] = np.where(
            plasma[..., :-g, None, None],
            distribution(vx, vy, potential, cfg, **options),
            0.0,
        )
        sim.set_f(index, f)
        top = np.zeros_like(f[:, -g:])
        # For a rough wall the cutoff is evaluated on device at every substep.
        if index == 0:
            options = {"wall": -np.inf}
        top[:, :, g:-g, g:-g] = distribution(vx, vy, 0.0, cfg, **options)
        sim.add(bc.PrescribedInflow("y_high", species=index, f=top))
        if index == 0:
            sim.add(
                bc.ElectronInflowScale("y_high", electron=0, ion=1, wall_cutoff=True)
            )
    sim.add(bc.Periodic(axis=0))


def run(cfg: Config):
    grid = vls.Grid(
        n=(cfg.nx, cfg.ny),
        ngc=cfg.ngc,
        origin=(0.0, 0.0),
        size=(cfg.Lx, cfg.Ly),
        boundary_conditions={"x": "periodic", "y_high": "dirichlet"},
    )
    g = cfg.ngc
    x, y = grid.centers()
    spacing = cfg.spike_spacing * cfg.Lx
    spikes = np.array(cfg.spike_centers) * cfg.Lx
    # First matching spike, falling back to the last in the outer ghost columns.
    xc = np.select(
        [abs(x - c) <= spacing / 2 for c in spikes], spikes, default=spikes[-1]
    )
    eta = (x - xc) ** 2 + y**2 - (cfg.spike_radius * cfg.Lx) ** 2
    wall = cfg.wall
    surface = vls.ImmersedObject(eta, bc.Dirichlet(wall), bc.Absorbing())

    def velocity(bounds):
        origin, size = bounds
        return vls.VelocityGrid(n=(cfg.nvx, cfg.nvy), origin=origin, size=size)

    sim = vls.Simulation(
        grid,
        electrons="kinetic",
        objects=[surface],
        species=[
            vls.Species("e", cfg.me, -1.0, cfg.Te, velocity(cfg.electron_grid)),
            vls.Species("i", cfg.mi, 1.0, cfg.Ti, velocity(cfg.ion_grid)),
        ],
    )
    sim.set_permittivity(
        plus=np.full(grid.shape, cfg.eps_plasma),
        minus=np.full(grid.shape, cfg.eps_wall),
    )
    sim.dt = cfg.dt
    phi = np.zeros_like(eta)
    phi[g:-g, g:-g] = np.where(
        eta[g:-g, g:-g] > 0, wall * np.exp(-y[:, g:-g] / cfg.shape_factor), 0.0
    )
    sim.set_potential(phi)
    initialize_particles(sim, cfg, phi, eta >= 0)
    sim.set_poisson_solver(vls.Poisson1stOrder(max_iter=5000, omega=1.5))
    sim.add_diagnostic(
        vls.Diagnostic(
            format="h5",
            fields=["ni", "ne", "phi"],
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
