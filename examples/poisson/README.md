# Poisson Solver Convergence Test

Verification of the 2nd-order Poisson solver. Reproduces **Example 4.2** from Cho et al. (2019).

## Physics

A 2D Poisson equation on $[-1, 1]^2$ with a star-shaped immersed interface:

$$\phi(x,y) = r - (0.5 + 0.15 \sin(5\theta))$$

centered at $(\tfrac{\sqrt{5}}{50}, \tfrac{\sqrt{3}}{50})$. The dielectric permittivity is $10$ (outside) and $1$ (inside). Exact solutions for $u$ and the jump conditions are known analytically, so the numerical solution can be compared directly.

## Run

From the repository root, after [installation](../../README.md#install-from-source), run

```bash
OMP_NUM_THREADS=4 uv run python examples/poisson/main.py
uv run --with-requirements examples/poisson/requirements.txt python examples/poisson/convergence.py
```

The solver writes or replaces `poisson_{n}_000000.h5` in this directory for grids
of size 16, 32, 64, 128 and 256. The plotting script reads all five files.
Use `--ci` for just the 16 and 32 grids in `data/ci/poisson/`, or
`--out-dir PATH` to override the output directory. Pass the same options to both scripts.

The [native test](../../tests/cpp/test_poisson.cpp) checks the two coarsest grids in memory.

## Results

![Solution](figures/poisson_solution.png)

![Convergence Solution](figures/convergence_poisson_solution.png)

![Convergence Gradient](figures/convergence_poisson_gradient.png)

Numerical solution matches the exact solution. The convergence plot shows $\mathcal{O}(h^2)$ decay for both $u$ and $\nabla u$, confirming the 2nd-order accuracy.
