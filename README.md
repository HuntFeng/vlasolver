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
CUDA and external Kokkos packages. The core and Python extension can both build
without the legacy example dependencies.

### C++ example dependencies

The C++ examples need HDF5, HighFive and INIReader. On Ubuntu 24.04, install
the system libraries and build HighFive in a local prefix as in
[CI](.github/workflows/ci.yml).

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake curl libhdf5-dev libinih-dev
mkdir -p build-highfive
curl -fsSL https://github.com/BlueBrain/HighFive/archive/refs/tags/v2.10.1.tar.gz -o build-highfive/source.tar.gz
echo "60d66ba1315730494470afaf402bb40300a39eb6ef3b9d67263335a236069cce  build-highfive/source.tar.gz" | sha256sum -c -
tar -xzf build-highfive/source.tar.gz -C build-highfive
cmake -S build-highfive/HighFive-2.10.1 -B build-highfive/build \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_INSTALL_PREFIX="$PWD/build-highfive/prefix" \
  -DHIGHFIVE_USE_BOOST=OFF -DHIGHFIVE_EXAMPLES=OFF -DHIGHFIVE_UNIT_TESTS=OFF
cmake --install build-highfive/build
export CMAKE_PREFIX_PATH="$PWD/build-highfive/prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
```

Keep the prefix on `CMAKE_PREFIX_PATH` when configuring examples in a new shell.

## Usage

### Building

Build the OpenMP examples with pinned Kokkos and KokkosKernels 4.7.04.

```bash
cmake -B build-native -DCMAKE_BUILD_TYPE=Release -DVLASOLVER_FETCH_KOKKOS=ON \
  -DHIGHFIVE_USE_INSTALL_DEPS=ON
cmake --build build-native --parallel 4
```

For the shared library and unit tests alone, use a separate build directory.

```bash
cmake -B build-core -DCMAKE_BUILD_TYPE=Release -DVLASOLVER_FETCH_KOKKOS=ON \
  -DVLASOLVER_BUILD_LEGACY_EXAMPLES=OFF
cmake --build build-core --parallel 4
ctest --test-dir build-core --output-on-failure
```

Link CMake consumers to the `vlasolver` target. Call `sim.compute_diagnostics()` to
refresh `sim.state().diagnostics` in memory. The optional `vlasolver_legacy` target
provides the HDF5 writer and example output schedule.

### Running an Example

Run from the repository root. Use the small input for a quick check.

```bash
./build-native/cylinder examples/cylinder/input_ci.ini
```

Output is written in HDF5 format to the folder specified in the input file.

### Available Examples

| Example | Executable | Description |
|---|---|---|
| Cylinder | `./build-native/cylinder` | Plasma flow past a charged cylinder (reduced model, 1st-order Poisson) |
| Star | `./build-native/star` | Plasma flow past a star-shaped obstacle (reduced model, 2nd-order Poisson) |
| Sheath | `./build-native/sheath` | Plasma sheath formation (full two-species model) |
| Sheath (Rough Wall) | `./build-native/sheath_rough_wall` | Sheath with a rough wall boundary |
| Advection | `./build-native/advection` | Pure advection test — Gaussian blob around a cylinder (no Poisson) |
| Poisson | `./build-native/poisson` | Standalone Poisson interface problem with error analysis |

For advection and Poisson, pass a grid size such as `16`. The other examples
read an INI file under `examples/<name>/`.

### Running on an HPC Cluster

Load your site's compiler, CMake, CUDA and example dependencies. Configure
a fresh build directory on a filesystem shared with the compute node. This
example targets an A100. Change `AMPERE80` to match the allocated GPU.

```bash
cmake -B build-native-cuda -DCMAKE_BUILD_TYPE=Release \
  -DVLASOLVER_FETCH_KOKKOS=ON -DVLASOLVER_CUDA=ON -DKokkos_ARCH_AMPERE80=ON \
  -DHIGHFIVE_USE_INSTALL_DEPS=ON
sbatch run.sh star examples/star/input_ci.ini
```

Adjust the account and partition in [run.sh](run.sh) for your cluster. Submit
from the repository root with the same toolchain available in the job.
The script builds the selected target and runs it. With no arguments it uses
`star` and `examples/star/input.ini`. Set `VLASOLVER_BUILD_DIR` to select a
different configured build. For a local OpenMP smoke test, run

```bash
VLASOLVER_BUILD_DIR=build-native ./run.sh star examples/star/input_ci.ini
```

## Native Python build

Use Python 3.14 and a C++20 compiler with OpenMP support. The first build downloads
Kokkos and KokkosKernels 4.7.04 and compiles them with position-independent code.
The Python build omits the legacy C++ examples and needs no HighFive, HDF5 or INIReader
development packages.

```bash
uv sync
uv run --no-sync python -c "from vlasolver import _core; print(_core.backend)"

# Add h5py for plotting, checksums and the HDF5 regression tests
uv sync --extra io
```

For a regular installation use `pip install .` or `pip install ".[io]"`. Use
`vlasolver.backend` to check the compiled execution space.

For CUDA, put a compatible CUDA toolkit on `PATH` and select one Kokkos GPU
architecture. The bundled build selects `nvcc_wrapper` before compiler detection.
Set `NVCC_WRAPPER_DEFAULT_COMPILER` to choose its host compiler.

```bash
# A100
CMAKE_ARGS="-DVLASOLVER_CUDA=ON -DKokkos_ARCH_AMPERE80=ON" uv sync

# Existing OpenMP packages, with PIC if static
CMAKE_PREFIX_PATH=/path/to/prefix CMAKE_ARGS="-DVLASOLVER_FETCH_KOKKOS=OFF" uv sync
```

For separate installations set `Kokkos_ROOT` and `KokkosKernels_ROOT` in place of
`CMAKE_PREFIX_PATH`. For external CUDA packages use their matching `CXX` and add
the CUDA and architecture flags to `CMAKE_ARGS`.

`uv sync` keeps build tools in the environment for automatic rebuilds on import.
Editable builds under `build-python/` are separated by wheel tag, build type and
native build settings. Keep the same environment variables for subsequent syncs
or use `uv run --no-sync` to run the active build.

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

After [building the examples](#building), run the C++ tests and all nine toy cases.

```bash
export OMP_NUM_THREADS=4
uv sync --locked --no-dev --group test --extra io
ctest --test-dir build-native --output-on-failure
uv run --no-sync pytest tests --build-dir build-native --rtol=1e-8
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
uv run --no-sync python -I -c "from vlasolver import _core; print(_core.backend)"
uv run --no-sync pytest tests --build-dir build-native -k advection
```

## Advanced

### Debugging

Use a separate debug build. For CUDA, add the same GPU options as in the
[cluster example](#running-on-an-hpc-cluster) and use `cuda-gdb`.

```bash
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug -DVLASOLVER_FETCH_KOKKOS=ON \
  -DHIGHFIVE_USE_INSTALL_DEPS=ON
cmake --build build-debug --target cylinder --parallel 4
gdb --args ./build-debug/cylinder examples/cylinder/input_ci.ini
```

### Profiling

With Nsight Systems and Nsight Compute installed, profile a CUDA build.

```bash
# Timeline profiling (Nsight Systems)
nsys profile --stats=true ./build-native-cuda/star ./examples/star/input.ini

# Kernel-level profiling (Nsight Compute)
ncu --set full ./build-native-cuda/star ./examples/star/input.ini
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
