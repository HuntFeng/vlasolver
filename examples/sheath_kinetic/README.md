# 1D Kinetic Sheath (Full Two-Species)

A **full two-species** (electron + ion) Vlasov-Poisson simulation of a 1D kinetic sheath forming at a dielectric wall. Both species are evolved with the Vlasov equation.

## Physics

- **Domain**: $[0, 20] \times [0, 20]$ in $(x, y)$
- **Dielectric slab**: from $y=0$ up to $y / \lambda_D = 2.5$, with $\epsilon=4$. It absorbs plasma and accumulates surface charge
- **Normalization**: $T_i/T_e = 0.1$ and $m_i/m_e = 2 \times 1836$
- **Boundary conditions**: Periodic in $x$, Bohm sheath inflow/outflow in $y$

## Run and plot

From the repository root, run the example with HDF5 support and plot the final snapshot.

```bash
uv run python examples/sheath_kinetic/main.py
uv run --with-requirements examples/sheath_kinetic/requirements.txt python examples/sheath_kinetic/plottings.py
```

Both scripts use `config.py`. The default run writes HDF5 snapshots to
`data/sheath_kinetic` at step zero, every 300 steps and at the final step.
The plotter checks the saved configuration before writing `potential.png`
beside the snapshots.

For a 20-step smoke test, append `--ci` to both commands. This uses a small
grid and writes to `data/ci/sheath_kinetic`.

The wall publishes its previous charge before each field solve. Registering
`SurfaceCharge` with `deposit_at_solve=True` samples the initial and half-step
flux for the next solve.

## Results

![Potential](figures/potential.png)
