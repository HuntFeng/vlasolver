# Vlasolver

A unified second-order immersed-boundary and ghost-fluid method on a single Cartesian mesh for the Vlasov-Poisson system with complex boundaries.

Simulate the Vlasov–Poisson system on Cartesian grids with embedded objects.

Define species, boundaries and diagnostics in Python. Run the C++ solver on CPUs with OpenMP or NVIDIA GPUs with CUDA.

**Plasma flow around a star**

| Ion number density | Potential |
| --- | --- |
| ![Ion number density around a star](examples/star/figures/number_density.png) | ![Electric potential around a star](examples/star/figures/potential.png) |

## Install from source

You'll need a C++20 compiler with OpenMP. The default build downloads Kokkos
and KokkosKernels. See [build options](#build-options) for CUDA prerequisites and existing packages.

From the repository root, choose one build and check the backend.

```bash
# OpenMP on CPUs is the default build
uv sync

# For CUDA build
# AMPERE80 targets the NVIDIA A100. Replace it with your GPU architecture.
CMAKE_ARGS="-DVLASOLVER_CUDA=ON -DKokkos_ARCH_AMPERE80=ON" uv sync

uv run python -c "import vlasolver as vls; print(vls.backend)"
```

`uv sync` creates a Python 3.14 environment with CMake and installs
Vlasolver in editable mode. After editing Python or C++ files, just rerun your script.
Vlasolver rebuilds changed C++ code on import.

For a regular install with pip, run `python -m pip install .` in an active
Python 3.14 virtual environment. Use `python` in place of `uv run python` below.

## Run an example

The cylinder simulation writes HDF5 snapshots to `data/cylinder/`.
Rerunning replaces snapshots with matching names. The plot uses step 300.

```bash
uv run python examples/cylinder/main.py
uv run --with-requirements examples/cylinder/requirements.txt \
    python examples/cylinder/plottings.py
```

With pip, install the plotting dependencies first with
`python -m pip install -r examples/cylinder/requirements.txt`, then run
`python examples/cylinder/plottings.py`.

## Write a simulation

Save this as `main.py` and run `uv run python main.py`. It prints the mean ion
density at steps 0, 2, 4 and 5.

```python
import numpy as np
import vlasolver as vls

with vls.session():
    grid = vls.Grid(n=(8, 9, 4, 6), ngc=3, origin=(0, 0), size=(1, 1))
    ion = vls.Species("i", m=1, q=1, T=1, v_origin=(-2, -3), v_size=(4, 6))
    sim = vls.Simulation(grid, [ion])
    sim.dt = 0.001
    sim.set_surface(np.ones(grid.shape[:2]))
    sim.set_f(0, np.full(grid.shape, 1 / 24))
    sim.add(vls.bc.Periodic(axis=0))
    sim.add(vls.bc.Periodic(axis=1))

    def report_density(state):
        g = state.grid.ngc
        density = state.get_n(0)[g:-g, g:-g]
        print(state.step_index, state.time, density.mean())

    sim.add_diagnostic(report_density, period=2, initial=True, final=True)
    sim.initialize()
    sim.run(5)
```

- Use one `vls.session()` per process. It can hold several simulations.
- Set interior cell counts in `grid.n` in `(x, y, vx, vy)` order.
  `grid.shape` includes ghost cells on both sides of each axis.
- Species indices start at zero. Use `grid.velocity_centers(ion)` for interior
  velocity coordinates, or pass `ghosts=True` for the full velocity grid.
- For a self-consistent field, add `vls.bc.Potential` and call
  `sim.set_poisson_solver(vls.Poisson1stOrder())` before initialization.
  [Star](examples/star/main.py) uses the second-order solver.

### Initialize spatial fields

Before `sim.initialize()`, pass C-contiguous NumPy arrays of dtype `float64`
and shape `grid.shape[:2]`. Each setter copies its inputs. The new names
`set_surface`, `set_potential` and `set_permittivity` replace `set_eta`,
`set_phi` and `set_eps`. Getters retain their mathematical names.

```python
x, y = grid.centers()
surface = (x - 0.5)**2 + (y - 0.5)**2 - 0.1**2
sim.set_surface(surface)
sim.set_potential(np.where(surface <= 0, -5., 0.))
sim.set_permittivity(plus=np.ones_like(surface), minus=np.full_like(surface, 1000.))
```

`grid.center(i, j)` uses full array indices. `grid.centers()` returns a column
and row including ghosts. Use `ghosts=False` for the interior. For fields
depending only on one coordinate, broadcast explicitly with
`np.broadcast_to(y + 1., grid.shape[:2]).copy()`. Supply both material
permittivities across the whole grid so the solver can interpolate each side.

### Save diagnostics

Register a `Diagnostic` before initialization. For example, a species named
`i` has density `ni` and distribution `fi`.

```python
sim.add_diagnostic(vls.Diagnostic(
    fields=["ni", "phi"], period=100, path="data", prefix="fields",
    derived={"E": lambda state: np.hypot(state.get_Ex(), state.get_Ey())},
))
sim.initialize()
sim.run(350)
```

This writes steps 0, 100, 200, 300 and 350 to files such as
`data/fields_000100.h5`. Each derived function supplies one spatial dataset
including ghosts. You can omit `fields` for derived-only output. Pass
`attrs` as a mapping or dataclass to supplement the standard step, time,
time step and grid attributes. Use distinct prefixes for separate schedules.

Omit `period` for initial and final output only. `step()` and `advance()`
trigger periodic output only. Use `run(n, finalize_output=False)` between
segments to skip intermediate final snapshots. By default a nonempty
`run()` flushes final output, and `vls.session()` closes all registered writers.
Plain callbacks opt into initial and final calls separately. For standalone
arrays, see [the Poisson example](examples/poisson/main.py) for direct use of
`vlasolver.io.HDF5Writer`.

## Build options

Set the variables below before installing. If you change build options later,
run `uv sync --reinstall-package vlasolver` or repeat `python -m pip install .`.

For CUDA, put `nvcc` on `PATH`, use a supported host compiler and leave
`CXX` unset for automatic wrapper selection.

| Flag | Default | Explanation |
|---|---|---|
| `-DVLASOLVER_CUDA` | `OFF` | Use OpenMP on CPUs (default). |
| `-DKokkos_ARCH_AMPERE80` | `OFF` | For an NVIDIA A100, set this flag and `VLASOLVER_CUDA` to `ON`. |
| `-DVLASOLVER_FETCH_KOKKOS` | `ON` for Python, `OFF` for C++ | Set to `OFF` to use installed Kokkos and KokkosKernels. |
| `-DCMAKE_BUILD_TYPE` | `Release` | Optimize for performance. Python installs default to Release and standalone C++ builds default to Debug. |

For installed packages, export `Kokkos_ROOT` and `KokkosKernels_ROOT` or set
`CMAKE_PREFIX_PATH` to their shared prefix. Use compatible compilers and
backends, position-independent static libraries and KokkosKernels with
experimental sparse solvers enabled. For external CUDA, export
`CXX="$Kokkos_ROOT/bin/nvcc_wrapper"`.

## Standalone C++ build

To use Vlasolver directly from C++, run these commands from the repository
root with CMake 3.22 or newer. This builds the OpenMP library in Release
mode and downloads Kokkos and KokkosKernels.

```bash
cmake -B build-native -DCMAKE_BUILD_TYPE=Release -DVLASOLVER_FETCH_KOKKOS=ON
cmake --build build-native --parallel 4
cmake --install build-native --prefix "$PWD/build-install"
```

Add the absolute path to `build-install` to `CMAKE_PREFIX_PATH` when
configuring your project. In your [CMakeLists.txt](tests/consumer/CMakeLists.txt),
replace `my_app` with your target name.

```cmake
find_package(vlasolver CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE vlasolver::vlasolver)
```
