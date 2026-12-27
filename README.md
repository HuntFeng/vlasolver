# Noise-Free Grid-based Vlasov Modeling of Plasma-Object Interactions via a Unified Ghost-Fluid Immersed-Boundary Method

Vlasolver is a high-performance C++ code for simulating the **Vlasov-Poisson system** on Cartesian grids with **complex boundaries** (objects embedded in the plasma domain). It is built on the [Kokkos](https://github.com/kokkos/kokkos) ecosystem for performance portability across CPUs and GPUs (CUDA, HIP, OpenMP, Serial, etc).

Plasma flow around a star!
|Number density (Ion) | Potential |
|--|--|
| ![Star](examples/star/figures/number_density.png) | ![Star](examples/star/figures/potential.png) |

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [Building](#building)
  - [Running an Example](#running-an-example)
  - [Available Examples](#available-examples)
  - [Running on an HPC Cluster](#running-on-an-hpc-cluster)
- [Native Python build](#native-python-build)
- [Native regression tests](#native-regression-tests)
- [Advanced](#advanced)
  - [Debugging](#debugging)
  - [Profiling](#profiling)
- [Contribution](#contribution)
- [References](#references)

## Overview

- **Second Order Accuracy**: Entire code is 2nd order accurate
- **Positivity Preserving**: A boundary-aware advection scheme with a modified positivity-preserving flux limiter[^xiong2014]
- **Immersed Boundary Method**: Vlasov solver uses IBM for complex boundary handling
- **Boundary-Capturing Poisson Solvers**:
  - 1st-order solver with red-black Gauss-Seidel iterative solving[^liu2000]
  - 2nd-order solver with GMRES & ILU preconditioner[^cho2019]
- **Unified Coupling**: Both Vlasov and Poisson solvers share the same Cartesian grid
- **Two simulation modes:**
  - **Full** — Multi-species code
  - **Reduced** — Single ion species with Boltzmann electrons
- **HDF5 output** in VTKHDF format for visualization with ParaView or the included Python tools.

## Prerequisites

Use a C++20 compiler with OpenMP support and CMake 3.22 or newer. For Python
development, install uv and use Python 3.14. CUDA builds also need a compatible
toolkit on `PATH` and a Kokkos architecture matching the target GPU.

## Installation

For Python development, run `./dev.sh` from the checkout. It uses uv to sync
the locked environment with the `io` extra and opens a Bash shell. Pass a
command to run it directly.

```bash
./dev.sh python -c "from vlasolver import _core; print(_core.backend)"
```

The [native Python build](#native-python-build) also supports a minimal install,
CUDA and external Kokkos packages.

## Usage

### Building

Build the standalone C++ library and tests with pinned Kokkos and KokkosKernels.

```bash
cmake -B build-native -DCMAKE_BUILD_TYPE=Release -DVLASOLVER_FETCH_KOKKOS=ON
cmake --build build-native --parallel 4
OMP_NUM_THREADS=4 ctest --test-dir build-native --output-on-failure
```

Install the standalone library, headers and CMake package into a fresh prefix.
The bundled build installs Kokkos and KokkosKernels there too.

```bash
cmake --install build-native --prefix "$PWD/build-install"
cmake -S tests/consumer -B build-consumer -DCMAKE_PREFIX_PATH="$PWD/build-install"
cmake --build build-consumer
build-consumer/consumer
```

Downstream projects use `find_package(vlasolver CONFIG REQUIRED)` and
`target_link_libraries(my_app PRIVATE vlasolver::vlasolver)`. For an external
build, keep the same Kokkos prefix discoverable when configuring the consumer.
Python installs contain the runtime library and extension only.

### Running an Example

Run from the repository root. Use `--ci` for a small regression case.

```bash
uv run --extra io python examples/cylinder/main.py --ci
```

The driver writes snapshots under `data/ci/cylinder/`. Omit `--ci` for the full
simulation under `data/cylinder/`. The other examples follow the same convention.
Each script defines its run parameters in Python. Matching snapshots are replaced
on reruns and other files in the directory are preserved.

### Available Examples

| Driver | Description |
|---|---|
| [cylinder](examples/cylinder/main.py) | Ion beam past a charged cylinder with Boltzmann electrons |
| [star](examples/star/main.py) | Ion beam past a star with second-order Poisson |
| [sheath](examples/sheath/main.py) | Kinetic sheath at a fixed wall potential |
| [sheath_kinetic](examples/sheath_kinetic/main.py) | Charging dielectric wall |
| [sheath_rough_wall](examples/sheath_rough_wall/main.py) | Sheath around rounded spikes |
| [sheath_oml](examples/sheath_oml/main.py) | Charging cylinder with orbital-motion-limited inflow |

### Running on an HPC Cluster

Install on a filesystem shared with the compute nodes. Load the same compiler,
CUDA and external Kokkos modules when building and running. For an A100, from
the checkout with a fresh Python 3.14 environment:

```bash
uv venv --python 3.14
source .venv/bin/activate
CMAKE_ARGS="-DVLASOLVER_CUDA=ON -DKokkos_ARCH_AMPERE80=ON" uv --no-config pip install ".[io]"
```

Inside a single-GPU Slurm allocation, activate that environment and check
library discovery on the compute node before starting a long run.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
srun --ntasks=1 python -c 'import vlasolver as vls; print(vls.backend)'
srun --ntasks=1 python examples/star/main.py --ci
```

Expect `Cuda` and snapshots under `data/ci/star/`. For your own driver, save
the [callback example](#running-a-python-simulation) as `main.py` and run
`srun --ntasks=1 python main.py`. Each task starts an independent simulation.
For batch jobs, adjust the account and partition in [run.sh](run.sh) and run
`sbatch run.sh star --ci` from the checkout. Omit `--ci` for the full case.

## Native Python build

Use Python 3.14, a C++20 compiler with OpenMP, and CMake 3.22 or newer.
The default source build downloads Kokkos and KokkosKernels 4.7.04 and builds
both with position-independent code. For a regular install, activate a fresh
virtual environment, choose one configuration below, then run **one** installer
from the checkout. Use a new shell when switching configurations.

| Build | Environment before installing |
|---|---|
| OpenMP (default) | `unset CMAKE_ARGS` |
| CUDA (RTX A1000) | `export CMAKE_ARGS="-DVLASOLVER_CUDA=ON -DKokkos_ARCH_AMPERE86=ON"` |
| External OpenMP | `export Kokkos_ROOT=/path/to/kokkos KokkosKernels_ROOT=/path/to/kokkos-kernels CMAKE_ARGS=-DVLASOLVER_FETCH_KOKKOS=OFF` |

| Installer | Base | With HDF5 examples and diagnostics |
|---|---|---|
| uv | `uv --no-config pip install .` | `uv --no-config pip install ".[io]"` |
| pip | `python -m pip install .` | `python -m pip install ".[io]"` |

For a regular uv install, `--no-config` bypasses the checkout’s editable-build
settings so uv installs build dependencies in an isolated environment.
Check the installed backend with `python -I -c 'import vlasolver; print(vlasolver.backend)'`.
Only the `io` extra requires h5py.

- **CUDA** needs `nvcc` on `PATH` and a host compiler supported by the toolkit.
  Select exactly one GPU architecture. Leave `CXX` unset for automatic wrapper
  selection. Set `NVCC_WRAPPER_DEFAULT_COMPILER` to select the host compiler.
- **External packages** must use compatible compilers and backends. Build static
  libraries with PIC and enable experimental sparse solvers in KokkosKernels.
  For a common prefix, use `export CMAKE_PREFIX_PATH=/path/to/prefix` instead of the
  two root variables. For external CUDA, set `export CXX="$Kokkos_ROOT/bin/nvcc_wrapper"`
  and append the CUDA and matching architecture flags to the external configuration.
  Keep any required shared libraries visible at runtime.

For development, `uv sync` or `uv sync --extra io` uses the same build settings
and keeps build tools available for automatic rebuilds on import. Editable
builds under `build-python/` are separated by wheel tag, build type and native
settings. Preserve the environment variables on subsequent syncs or use
`uv run --no-sync` to run the active build.

### Running a Python simulation

Use one Kokkos session per process. It can contain multiple simulations.
Session exit stops stepping and defers native cleanup until the last simulation
and prescribed inflow profile are released. For manual lifetime management,
pair `vlasolver.initialize()` with `vlasolver.finalize()`.

```python
import numpy as np
import vlasolver as vls

with vls.session():
    grid = vls.Grid(n=(8, 9, 4, 6), ngc=3, origin=(0, 0), size=(1, 1))
    ion = vls.Species("i", m=1, q=1, T=1, v_origin=(-2, -3), v_size=(4, 6))
    sim = vls.Simulation(grid, [ion])
    sim.dt = 0.001
    sim.set_eta(np.ones(grid.shape[:2]))
    sim.set_f(0, np.full(grid.shape, 1 / 24))
    sim.add(vls.bc.Periodic(axis=0))
    sim.add(vls.bc.Periodic(axis=1))

    def report_density(state):
        g = state.grid.ngc
        density = state.get_n(0)[g:-g, g:-g]
        print(state.step_index, state.time, density.mean())

    sim.add_diagnostic(report_density, period=2, initial=True, final=True)
    sim.initialize()
    sim.run(5, finalize_output=True)
```

`grid.n` counts interior cells. `grid.shape` includes `ngc` ghost cells on each
side of every axis in `(x, y, vx, vy)` order. Spatial fields use the first two
axes. Species indices start at zero. Getters return independent C-contiguous
NumPy copies. The example reports the interior mean at steps 0, 2, 4 and 5.

Register functions or callable objects with a positive integer period. Periods
count completed steps across calls to `run(nsteps)`, `step()` and `advance(nsteps)`.
Register before initialization for `initial=True`. On the last run segment,
use `finalize_output=True` to include callbacks marked `final=True` even between
periods. Each registration runs at most once per step. A zero-step run emits nothing.

Native advancement releases the GIL between callbacks. At each output step,
the solver computes diagnostics once, then calls Python callbacks in registration
order with the GIL held. Avoid concurrent access to the simulation or its hooks.

To solve for the field, add a potential boundary hook such as
`sim.add(vls.bc.Potential(x="periodic", y=("dirichlet", 0.0)))` and call
`sim.set_poisson_solver(vls.Poisson1stOrder())` before `sim.initialize()`.
The alternative `vls.Poisson2ndOrder()` requires at least three ghost layers.

## Native regression tests

After [building the library and tests](#building), run CTest and the six Python examples.

```bash
export OMP_NUM_THREADS=4
uv sync --locked --no-dev --group test --extra io
ctest --test-dir build-native --output-on-failure
uv run --no-sync pytest tests --rtol=1e-8
```

For CUDA, use a fresh build directory and add the same CUDA and architecture
options to both `CMAKE_ARGS` for uv and the CMake configure command. Run on
a node with the matching GPU.

To reuse the CI OpenMP dependencies across builds, run these commands first.

```bash
cmake -S .github/kokkos -B build-kokkos -DCMAKE_INSTALL_PREFIX="$PWD/build-prefix"
cmake --build build-kokkos --parallel 4
cmake --install build-kokkos
export CMAKE_PREFIX_PATH="$PWD/build-prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export CMAKE_ARGS=-DVLASOLVER_FETCH_KOKKOS=OFF
```

Set `-DVLASOLVER_FETCH_KOKKOS=OFF` on the CMake configure command too.
On a cluster with compatible Kokkos and KokkosKernels modules, load those
modules and use the site prefixes instead. Inside a compute allocation, check
the import and run a single case after building.

```bash
srun --ntasks=1 .venv/bin/python -I -c "import vlasolver; print(vlasolver.backend)"
.venv/bin/python -m pytest tests/test_regression.py -k cylinder --runner="srun --ntasks=1"
```

## Advanced

### Debugging

Use a separate debug build. For CUDA, add the same GPU options as in the
[cluster example](#running-on-an-hpc-cluster) and use `cuda-gdb`.

```bash
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug -DVLASOLVER_FETCH_KOKKOS=ON
cmake --build build-debug --target test_advection --parallel 4
gdb --args ./build-debug/test_advection
```

### Profiling

With Nsight Systems and Nsight Compute installed, profile a CUDA build.

```bash
# Timeline profiling (Nsight Systems)
nsys profile --stats=true .venv/bin/python examples/star/main.py --ci

# Kernel-level profiling (Nsight Compute)
ncu --set full .venv/bin/python examples/star/main.py --ci
```

## Contribution

You are welcome to contribute! Feel free to
- Add new examples (e.g., new geometries, physics scenarios, or test cases).
- Implement new features (e.g., new boundary conditions, higher-order schemes, etc).
- Improve documentation or add new Python post-processing tools.

For major changes, please open an issue first to discuss what you would like to change.

## References

[^xiong2014]: Xiong, T. et al. (2014). *A high-order positivity-preserving finite volume scheme for the Vlasov-Poisson equations.*

[^liu2000]: Liu, X. D. et al. (2000). *A boundary condition capturing method for Poisson's equation on irregular domains.* Journal of Computational Physics, 160(1), 151–178.

[^cho2019]: Cho, H. et al. (2019). *A second-order boundary condition capturing method for solving the elliptic interface problems on irregular domains.* Journal of Scientific Computing, 81, 1512–1535.

Additional reference papers are available in the `papers/` directory.
