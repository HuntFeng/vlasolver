"""Generate the Cho et al. Example 4.2 fields used by convergence.py."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import vlasolver as vls


def solve(n):
    g = 3
    grid = vls.Grid(n=(n, n, 1, 1), ngc=g, origin=(-1., -1.), size=(2., 2.))
    centers = -1. + (np.arange(n + 2 * g) - g + 0.5) * grid.dx
    x, y = np.meshgrid(centers, centers, indexing="ij")
    dx = x - 0.02 * np.sqrt(5)
    dy = y - 0.02 * np.sqrt(3)
    eta = np.hypot(dx, dy) - (0.5 + 0.15 * np.sin(5 * np.arctan2(dy, dx)))

    # Even resolutions keep the logarithmic singularity off cell centers.
    r2 = x**2 + y**2
    outside = 0.1 * r2**2 - 0.01 * np.log(2 * np.sqrt(r2))
    coeff = 4 * r2 - 0.1 / r2 - 2
    return vls.Poisson2ndOrder().solve_dirichlet(
        grid, eta=eta, eps_plus=10., eps_minus=1.,
        rho=np.where(eta < 0, -4., -16 * r2),
        boundary=outside, jump=outside - r2,
        flux_jump=np.stack((coeff * x, coeff * y), axis=-1),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ci", action="store_true", help="run only the two coarsest grids")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out_dir = args.out_dir or (Path("data/ci/poisson") if args.ci else Path(__file__).resolve().parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    with vls.session():
        for n in (16, 32) if args.ci else (16, 32, 64, 128, 256):
            phi, field = solve(n)
            path = out_dir / f"poisson_{n}_0.h5"
            temporary = path.with_suffix(".h5.part")
            with h5py.File(temporary, "w") as output:
                cells = output.create_group("VTKHDF/CellData")
                cells["phi"] = phi.ravel()
                cells["Ex"] = field[..., 0].ravel()
                cells["Ey"] = field[..., 1].ravel()
            temporary.replace(path)
            print(f"Wrote {path}")
