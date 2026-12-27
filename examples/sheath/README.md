# 1D Plasma Sheath (Full Two-Species)

A **full two-species** (electron + ion) Vlasov-Poisson simulation of a plasma sheath forming at a floating wall. Both species are evolved with the Vlasov equation; electrons are reflected by the sheath electric field while ions are accelerated toward the wall.

## Physics

- **Domain**: $[0, 20] \times [0, 20]$ in $(x, y)$
- **Wall**: at $y = 0$, biased to the floating potential $\phi_w = -\ln\sqrt{m_i / (2\pi m_e)}$
- **Normalization**: $T_e = 1$, $T_i = 0.1$, $m_i/m_e = 2 \times 1836$
- **Boundary conditions**: Periodic in $x$, Bohm sheath inflow/outflow in $y$
- **Initial distribution**: Maxwellian for both species
- **1st-order immersed interface Poisson solver**

## Run

From the repository root, run the Python driver with HDF5 support.

```bash
uv run python examples/sheath/main.py
```

Append `--ci` for the small regression case. The full run writes to
`data/sheath/` and the regression case writes to `data/ci/sheath/`.

## Analysis

```bash
uv run --with-requirements examples/sheath/requirements.txt python examples/sheath/make_plots.py        # 1D line plots
uv run --with-requirements examples/sheath/requirements.txt python examples/sheath/sheath.py            # ODE comparison with scipy
```

## Results

![Potential and Density](figures/potential_and_density.png)

![Charge Density](figures/distribution.png)


Near the wall ($y \to 0$), the potential drops sharply, electrons are repelled, and ions are accelerated to the Bohm velocity. The charge density shows the characteristic positive space-charge region at the sheath edge.

The `sheath.py` script also solves the 1D sheath ODE using `scipy.integrate.solve_bvp` for code-to-code comparison against a semi-analytic Bohm sheath model.
