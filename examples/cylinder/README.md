# Plasma Flow Past a Charged Cylinder

A Vlasov-Poisson simulation of a plasma flowing past a grounded, charged cylinder. Uses the **reduced model** (single ion species with Boltzmann electrons) and a 1st-order Poisson solver.

## Physics

- **Domain**: $[0, 1] \times [0, 0.5]$
- **Obstacle**: Circular cylinder centered at $(0.375, 0)$, radius $0.125$
- **Interior permittivity**: 1000 (conductor), exterior: 1 (plasma)
- **Cylinder potential**: held at a constant negative value
- **Boundary conditions**: Ions injected from the left (shifted Maxwellian with $v_x = 5$), reflective top/bottom, zero-inflow right
- **No initial particles** — the plasma builds up from the injection

## Run

From the repository root, run the Python driver with HDF5 support.

```bash
uv run python examples/cylinder/main.py
```

Append `--ci` for the small regression case. The full run writes to
`data/cylinder/` and the regression case writes to `data/ci/cylinder/`.

## Analysis

```bash
uv run --with-requirements examples/cylinder/requirements.txt python examples/cylinder/make_plots.py
```

## Results

![Potential](figures/potential.png)

![E-field](figures/electric_field.png)

![Density](figures/number_density.png)

![Potential Profiles](figures/potential_profiles.png)

![E-field Profiles](figures/electric_field_profiles.png)
