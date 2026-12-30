# Plasma Sheath with Rough Wall

A two-species Vlasov-Poisson simulation of a plasma sheath adjacent to a rough wall with four hemispherical bumps. Demonstrates how non-planar geometry affects the sheath structure.

## Physics

- **Domain**: $[0, 20] \times [0, 20]$
- **Wall geometry**: Four hemispherical bumps along the bottom boundary:
  - Radius: $0.06 L_x$, spacing: $0.24 L_x$, starting from $x = 0.13 L_x$
  - Interior permittivity: 1000 (dielectric solid)
- **Wall potential**: $\phi_w = -4$ (fixed Dirichlet)
- **Top boundary**: $\phi = 0$ (Dirichlet)
- **Left/right**: Periodic
- **Grid**: $50 \times 100$ spatial, $50 \times 50$ velocity
- **1st-order immersed interface Poisson solver**

## Run

From the repository root, run the Python driver with HDF5 support.

```bash
uv run python examples/sheath_rough_wall/main.py
```

Append `--ci` for the small regression case. The full run writes to
`data/sheath_rough_wall/` and the regression case writes to `data/ci/sheath_rough_wall/`.

## Analysis

```bash
uv run --with-requirements examples/sheath_rough_wall/requirements.txt python examples/sheath_rough_wall/make_plots.py
```

## Results

![Potential](figures/potential.png)

![Charge Density](figures/number_density_electron.png)

The sheath contours follow the bump geometry rather than forming a planar layer. The potential isosurfaces curve around each protrusion, and the charge density shows localized enhancement near the bump tips. Compare with the flat-wall sheath example to see the geometric effect.
