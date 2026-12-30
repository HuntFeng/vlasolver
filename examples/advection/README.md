# Advection Convergence Test

Pure advection — the Vlasov equation without a Poisson solver. A Gaussian density pulse is initialized at $x = 0.2$ and advects with constant velocity $(v_x, v_y) = (0.1, 0)$ through a $[0,1] \times [0, 0.5]$ domain. A semi-circular immersed obstacle (center at $(0.375, 0)$, radius $0.125$) acts as a wall; the pulse simply flows around it since no electric field couples back.

All boundaries are periodic. This tests the advection operator and immersed boundary.

## Run

After [building the native tests](../../README.md#building), run

```bash
OMP_NUM_THREADS=4 ctest --test-dir build-native -R '^advection$' -V
```

[The C++ test](../../tests/cpp/test_advection.cpp) checks errors at resolutions
16, 32 and 64 in memory. The plots below and the Python plotting scripts in this
directory refer to archived HDF5 runs.

## Results

![Convergence](figures/convergence_advection.png)
