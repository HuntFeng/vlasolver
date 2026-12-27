# Poisson Solver Convergence Test

Verification of the 2nd-order Poisson solver. Reproduces **Example 4.2** from Cho et al. (2019).

## Physics

A 2D Poisson equation on $[-1, 1]^2$ with a star-shaped immersed interface:

$$\phi(x,y) = r - (0.5 + 0.15 \sin(5\theta))$$

centered at $(\tfrac{\sqrt{5}}{50}, \tfrac{\sqrt{3}}{50})$. The dielectric permittivity is $10$ (outside) and $1$ (inside). Exact solutions for $u$ and the jump conditions are known analytically, so the numerical solution can be compared directly.

## Run

After [building the native tests](../../README.md#building), run

```bash
OMP_NUM_THREADS=4 ctest --test-dir build-native -R '^poisson$' -V
```

[The C++ test](../../tests/cpp/test_poisson.cpp) checks errors at resolutions
16 and 32 in memory. The plots below and the Python plotting scripts in this
directory refer to archived HDF5 runs.

## Results

![Solution](figures/poisson_solution.png)

![Convergence Solution](figures/convergence_poisson_solution.png)

![Convergence Gradient](figures/convergence_poisson_gradient.png)

Numerical solution matches the exact solution. The convergence plot shows $\mathcal{O}(h^2)$ decay for both $u$ and $\nabla u$, confirming the 2nd-order accuracy.
