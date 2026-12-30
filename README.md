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

Each Python example keeps shared settings in its own `config.py`. Run the
simulation and its plotting or animation scripts from the same directory.
For a small regression run, pass `--ci` to both the simulation and the
scripts that read its snapshots.

The cylinder simulation writes HDF5 snapshots to `data/cylinder/`.
Rerunning replaces snapshots with matching names. The plot uses step 300.

```bash
uv run python examples/cylinder/main.py
uv run --with-requirements examples/cylinder/requirements.txt \
    python examples/cylinder/make_plots.py
```

For cluster users, an [example Slurm script](run.sh.example) is available.

With pip, install the plotting dependencies first with
`python -m pip install -r examples/cylinder/requirements.txt`, then run
`python examples/cylinder/make_plots.py`.

## Write a simulation

Save this as `main.py` and run `uv run python main.py`. It prints the mean ion
density at steps 0, 2, 4 and 5.

```python
import numpy as np
import vlasolver as vls

with vls.session():
    grid = vls.Grid(n=(8, 9), ngc=3, origin=(0, 0), size=(1, 1))
    velocity = vls.VelocityGrid(n=(4, 6), lower=(-2, -3), upper=(2, 3))
    ion = vls.Species(
        "i",
        m=1,
        q=1,
        T=1,
        velocity=velocity,
        boundary_conditions={"x": "periodic", "y": "periodic"},
    )
    sim = vls.Simulation(grid, [ion])
    sim.dt = 0.001
    sim.set_surface(np.ones(grid.shape))
    sim.set_f(0, np.full(sim.distribution_shape, 1 / 24))

    def report_density(state):
        g = state.grid.ngc
        density = state.get_n(0)[g:-g, g:-g]
        print(state.step_index, state.time, density.mean())

    sim.add_diagnostic(report_density, period=2, initial=True, final=True)
    sim.initialize()
    sim.run(5)
```

- Use one `vls.session()` per process. It can hold several simulations.
- `grid.n` gives interior spatial counts in `(x, y)` order. `grid.shape`
  includes ghosts. Distributions use `sim.distribution_shape` in
  `(x, y, vx, vy)` order, including ghosts on all four axes.
- Both grids accept `lower` and `upper` or `origin` and `size`. Specify exact
  counts with `n` or target spacings with `widths`. For example,
  `vls.Grid(lower=(0, 0), upper=(1, 1), widths=(0.3, 0.2))` gives
  `n=(3, 5)` and `widths=(1/3, 1/5)`. Counts round to the nearest positive
  integer, with ties rounded up. The domain stays fixed.
- Each species has its own velocity bounds, and species must share
  `velocity.n`. Use `ion.velocity.widths`, `ion.velocity.edges`
  and `ion.velocity.centers()` for the resolved bin widths, edge arrays and
  broadcastable centers. Use `grid.velocity_centers(ion, ghosts=True)` to
  include ghost bins. Species indices start at zero.
- For a self-consistent field, set `grid` boundary conditions and call
  `sim.set_poisson_solver(vls.Poisson1stOrder())` before initialization.
  [Star](examples/star/main.py) uses the second-order solver.

### Boundary conditions

Use `boundary_conditions` on the grid for the potential and on each species
for its distribution. Specify both faces with `x` or `y`, or use `x_low`,
`x_high`, `y_low` and `y_high`. Periodic faces must be paired. An axis and
one of its faces cannot appear together.

```python
from vlasolver import bc

grid = vls.Grid(
    n=(32, 64),
    lower=(0.0, 0.0),
    upper=(1.0, 2.0),
    boundary_conditions={
        "x": "periodic",
        "y_low": "neumann",
        "y_high": bc.Dirichlet(lambda x, y, t: -2 * np.sin(t)),
    },
)
ion = vls.Species(
    "i",
    1.0,
    1.0,
    1.0,
    vls.VelocityGrid(n=(16, 16), origin=(-4.0, -4.0), size=(8.0, 8.0)),
    boundary_conditions={
        "x": "periodic",
        "y_low": "absorbing",
        "y_high": bc.Injecting(lambda x, y, vx, vy: np.exp(-(vx**2) - vy**2)),
    },
)
wall = vls.ImmersedObject(
    geometry=lambda x, y: y - 0.25,
    potential_bc=bc.Dielectric(permittivity=4.0, surface_charge=bc.LocalCharge(0.0)),
    particle_bc=bc.Absorbing(),
)
sim = vls.Simulation(grid, [ion], objects=[wall])
sim.set_poisson_solver(vls.Poisson1stOrder(omega=1.0))
sim.add_diagnostic(vls.Diagnostic(fields=["phi", "ni", "sigma"], period=10))
sim.initialize()
sigma = sim.get_surface_charge(wall)
```

Run this setup inside `vls.session()`. The default ghost width is three.

* Grid faces default to zero Neumann. `bc.Neumann(gradient)` specifies
  $\partial\phi/\partial x$ or $\partial\phi/\partial y$ in potential per
  length, with the positive coordinate direction on both faces. Use
  `"symmetric"` for even reflection across an edge. `"dirichlet"` fixes zero.
* `bc.Dirichlet(value)` accepts a scalar, a full spatial array, a ghost
  slab, a tangential vector including ghosts, or a function of `(x, y)` or
  `(x, y, t)`. Coordinates are ghost cell centers. Static profiles run once.
  Timed profiles run at initialization and at each step midpoint.
* In a species dictionary, unspecified faces are open. `"open"` copies
  the nearest interior distribution. `"absorbing"` zeros incoming particles.
  `"reflecting"` reverses normal velocity on a symmetric velocity grid.
  Injection replaces incoming particles only. Its array or setup function
  must broadcast to the face slab with spatial ghosts and interior velocities.
  At a corner, an injecting face takes precedence over a mirror and the x
  reservoir wins when two reservoirs meet.
* A level set is positive in plasma and negative in solid. Supply an array
  including ghosts or a function of `(x, y)`. Use `bc.Dirichlet(-5.)` for a
  fixed wall. Fixed walls extend into the bottom ghost rows where they
  intersect `y_low`. The particle condition can be `bc.Absorbing()` or a
  mapping from each species name to that condition.
* Dielectrics integrate signed particle flux during spatial transport.
  Surface area per unit depth is estimated by projecting exposed grid
  faces onto the local tangent. `bc.UniformCharge(sigma0)` returns a scalar
  density averaged over this area and allows the potential to vary.
  `bc.LocalCharge(sigma0)` returns a spatial array sampled in solid cells
  adjacent to plasma, zero elsewhere. The interface must be resolved
  inside the domain. The `sigma` diagnostic writes one spatial dataset per
  dielectric, named `sigma_0`, `sigma_1`, etc. using indices in `sim.objects`.

### Initialize spatial fields

Before `sim.initialize()`, pass C-contiguous NumPy arrays of dtype `float64`
and shape `grid.shape`. Each setter copies its inputs. The new names
`set_surface`, `set_potential` and `set_permittivity` replace `set_eta`,
`set_phi` and `set_eps`. Getters retain their mathematical names.

```python
x, y = grid.centers()
surface = (x - 0.5) ** 2 + (y - 0.5) ** 2 - 0.1**2
sim.set_surface(surface)
sim.set_potential(np.where(surface <= 0, -5.0, 0.0))
sim.set_permittivity(plus=np.ones_like(surface), minus=np.full_like(surface, 1000.0))
```

`grid.center(i, j)` uses full array indices. `grid.centers()` returns a column
and row including ghosts. Use `ghosts=False` for the interior. For fields
depending only on one coordinate, broadcast explicitly with
`np.broadcast_to(y + 1., grid.shape).copy()`. Supply both material
permittivities across the whole grid so the solver can interpolate each side.

### Save diagnostics

Register a `Diagnostic` before initialization. For example, a species named
`i` has density `ni` and distribution `fi`.

```python
sim.add_diagnostic(
    vls.Diagnostic(
        fields=["ni", "phi"],
        period=100,
        path="data",
        prefix="fields",
        derived={"magnitude": lambda state: np.hypot(state.get_Ex(), state.get_Ey())},
    )
)
sim.initialize()
sim.run(350)
```

This writes steps 0, 100, 200, 300 and 350 to files such as
`data/fields_000100.hdf`. Open `data/fields.hdf.series` in ParaView. Each
derived function supplies one spatial dataset including ghosts. Output
contains only active cells, including solids. You can omit `fields` for
derived-only output. Pass `attrs` as a mapping or dataclass to supplement the
standard step, time, time step and grid attributes. Use distinct prefixes for
separate schedules. Use `format="h5"` for the legacy flattened `.h5` layout.

Omit `period` for initial and final output only. `step()` and `advance()`
trigger periodic output only. Use `run(n, finalize_output=False)` between
segments to skip intermediate final snapshots. By default a nonempty
`run()` flushes final output, and `vls.session()` closes all registered writers.
Plain callbacks opt into initial and final calls separately. For standalone
arrays, see [the Poisson example](examples/poisson/main.py) for direct use of
`vlasolver.io.HDF5Writer`.

### Read snapshots

```python
run = vls.open("data", prefix="fields")
snapshot = run[-1]
print(snapshot.step, snapshot.time, snapshot.field_time, snapshot.domain)
print(snapshot.mesh.keys, snapshot["phi"].values)
```

`vls.open` accepts a directory, a series file or an individual file. Each
snapshot owns its uniform mesh. Fields load on first access to `.values`.
Request `"f"` for all distributions or `"fi"` for species i. Read them through
`snapshot.species["i"].distribution`. Legacy flattened HDF5 files are also
readable. `snapshot.unavailable` lists missing metadata. Existing checksum
drivers use `format="h5"` for legacy uniform output.

The default `format="hdf"` stores shared points and one quad per active
cell under `/VTKHDF`. The solver's E components are padded with a zero z
component for VTK. Python returns only x and y. `/VLASolver` stores base
counts, bounds, species grids and optional distributions. Export a VTU
fallback with `vls.io.write_vtu(snapshot, "frame.vtu", fields=["phi"])`.

### Analysis and plotting

```python
import matplotlib.pyplot as plt

phi = snapshot["phi"]
fig, axes = plt.subplots(1, 2)
artist = phi.plot(ax=axes[0], cmap="coolwarm")
fig.colorbar(artist, ax=axes[0])
snapshot.mesh.plot(ax=axes[1])
uniform = phi.to_uniform(shape=(512, 256))
```

`mesh.vertices` computes four counterclockwise corners on demand. Its
leading dimension matches `mesh.keys`, `mesh.centers`, `mesh.widths`,
`mesh.areas` and `phi.values`. The field plot hides known solid cells by
default. Use `mask_solid=False` to show them. For E, pass `component="x"` or
`"y"` to plot a signed component. The default shows magnitude. Surface length
and recorded charge arrays are accessible in `snapshot.surface`. Matplotlib
is optional until plotting.

`to_uniform` treats each cell as constant, splits it by exact rectangle
overlap and divides the accumulated integral by the target pixel area.
It returns a NumPy array in x, y order, followed by component axes. The
full-domain integral includes solids by default. With `mask_solid=True`,
solid contributions are zero and partially covered pixels retain their full
area denominator.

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
