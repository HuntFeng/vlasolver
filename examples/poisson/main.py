"""Generate the Cho et al. Example 4.2 fields used by convergence.py."""

import numpy as np
import vlasolver as vls
from vlasolver.io import HDF5Writer

from config import G, ORIGIN, SIZE, parse_config, surface


def solve(n):
    grid = vls.Grid(n=(n, n), ngc=G, origin=ORIGIN, size=SIZE)
    x, y = grid.centers()
    eta = surface(x, y)

    # Even resolutions keep the logarithmic singularity off cell centers.
    r2 = x**2 + y**2
    outside = 0.1 * r2**2 - 0.01 * np.log(2 * np.sqrt(r2))
    coeff = 4 * r2 - 0.1 / r2 - 2
    return vls.Poisson2ndOrder().solve_dirichlet(
        grid,
        eta=eta,
        eps_plus=10.0,
        eps_minus=1.0,
        rho=np.where(eta < 0, -4.0, -16 * r2),
        boundary=outside,
        jump=outside - r2,
        flux_jump=np.stack((coeff * x, coeff * y), axis=-1),
    )


if __name__ == "__main__":
    out_dir, resolutions = parse_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    with vls.session():
        for n in resolutions:
            phi, field = solve(n)
            with HDF5Writer(
                out_dir, prefix=f"poisson_{n}", async_write=False
            ) as writer:
                writer.write(
                    0,
                    {"phi": phi, "Ex": field[..., 0], "Ey": field[..., 1]},
                    attrs=dict(step=0, n=(n, n, 1, 1), ngc=G, origin=ORIGIN, size=SIZE),
                )
            print(f"Wrote {out_dir}/poisson_{n}_000000.h5")
