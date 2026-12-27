- [x] bug: poisson example main.py missing
- [x] improve the python API design

**Field initialization decision** — callers use `vlasolver.Grid` to compute
NumPy arrays before calling `set_surface`, `set_potential` or
`set_permittivity`. The setters only validate and copy the arrays.

- Writer only keep the following args
```python
class Writer:
    def __init__(self, path, prefix="output", async_write=True)
        ...
```

- Make a new Diagnostic class
```python
class Diagnostic:
    def __init__(self, fields: List=None, period: int=None, derived=None, path="./", prefix="output", async_write=True, format="h5"):
    # format="h5" means default uses HDF5Writer

diag = Diagnostic(...)
sim.add_diagnostic(diag)
```

- I wonder if we can remove centers, velocity_centers in `Config` class? Instead, maybe we can expose the center() and velocity_centers() through `vlasolver.Grid` class?

## Python API design proposal for discussion

The array-only input contract is settled. The remaining API details are
proposals for discussion.

### 1. What a simulation script would look like

This sketch shows the proposed API. A complete cylinder example would also
configure the prescribed inflow and choose solver settings for that case.

```python
import numpy as np
import vlasolver as vls
from vlasolver import bc


def main():
    grid = vls.Grid(
        n=(128, 128, 64, 64),
        ngc=3,
        origin=(-5.0, -5.0),
        size=(10.0, 10.0),
    )
    ion = vls.Species(
        name="i", m=1.0, q=1.0, T=1.0,
        v_origin=(-5.0, -7.0),
        v_size=(20.0, 14.0),
    )
    sim = vls.Simulation(grid, [ion], electrons="boltzmann")
    sim.dt = 0.01

    x, y = grid.centers()
    surface = x**2 + y**2 - 1.0
    potential = np.where(surface <= 0, -5.0, 0.0)
    eps_p = np.ones_like(surface)
    eps_m = np.full_like(surface, 1000.0)

    sim.set_surface(surface)
    sim.set_permittivity(plus=eps_p, minus=eps_m)
    sim.set_potential(potential)

    sim.add(bc.ZeroInflow("x_high"))
    sim.add(bc.ReflectingY())
    sim.add(bc.Potential(x_low="dirichlet", object_value=-5.0))
    sim.set_poisson_solver(vls.Poisson2ndOrder())

    sim.add_diagnostic(vls.Diagnostic(
        fields=["ni", "phi", "Ex", "Ey"],
        period=100,
        path="./data/cylinder",
    ))

    sim.initialize()
    sim.run(1000)


if __name__ == "__main__":
    with vls.session():
        main()
```

### 2. Field initialization

All three setters take **precomputed NumPy arrays only**. Each field must be a
C-contiguous `float64` array of shape `grid.shape[:2]`, including ghost cells.
Call the setters before `initialize()` so solver setup sees the intended
geometry and material properties.

| Setter | Destination in Kokkos |
|---|---|
| `sim.set_surface(surface)` | `state.eta` |
| `sim.set_potential(potential)` | `state.phi` |
| `sim.set_permittivity(plus=eps_p, minus=eps_m)` | `state.eps_p` and `state.eps_m` |

Users handle broadcasting in NumPy. For example, a field that depends only
on `y` needs to span every `x` cell, including the ghost layers.

```python
_, y = grid.centers()
shape = grid.shape[:2]
surface = np.broadcast_to(y + 1.0, shape).copy()
sim.set_surface(surface)
sim.set_potential(np.zeros(shape, dtype=np.float64))
```

Expose the setters directly in [bindings/module.cpp](bindings/module.cpp).
Use the existing `Input` type with implicit conversions disabled and reuse
`copy_in` for each destination. Validate both permittivity arrays before
copying either one. After the copy, changes to the caller's arrays have no
effect on simulation state. No field evaluator, scalar overload, callable
dispatch or automatic broadcasting is needed.

### 3. Permittivity at material interfaces

[State](include/state.hpp) stores two fields, `eps_p` and `eps_m`. The
[first-order solver](src/poisson_1st_order.cpp) selects one value per cell
according to the sign of the surface. The
[second-order solver](src/poisson_2nd_order.cpp#L530) interpolates each
material's field independently at the interface.

| Quantity | Plasma | Plasma | Dielectric | Dielectric |
|---|---:|---:|---:|---:|
| Surface | +1.5 | +0.5 | −0.5 | −1.5 |
| Physical permittivity | 1 | 1 | 1000 | 1000 |
| `eps_p` | 1 | 1 | 1 | 1 |
| `eps_m` | 1000 | 1000 | 1000 | 1000 |

**Proposed signature** — keep the existing `plus` and `minus` arguments.
Each array describes one material over the entire grid so the second-order
solver can interpolate both sides independently. A single piecewise array
would lose that information.

```python
# Uniform material
eps = np.ones(grid.shape[:2], dtype=np.float64)
sim.set_permittivity(plus=eps, minus=eps)

# A dielectric that varies with position
x, y = grid.centers()
eps_m = 1000.0 + 10.0 * (x**2 + y**2)
sim.set_permittivity(plus=eps, minus=eps_m)
```

### 4. Grid coordinates

Move coordinate generation from the former `examples/common.py`
to `vlasolver.Grid`. The existing spatial helper assumes a zero origin.
Use the same origin, spacing, and ghost offsets as [Grid::center](include/grid.hpp).

```python
x, y = grid.center(i, j)                 # One cell, using full array indices
x, y = grid.centers()                    # All spatial cells
x, y = grid.centers(ghosts=False)        # Interior spatial cells
vx, vy = grid.velocity_centers(ion)       # Interior velocity cells
vx, vy = grid.velocity_centers(ion, ghosts=True)
```

The grid supplies cell counts and ghost width. The species supplies velocity
origin and extent, which can differ between ions and electrons. Return sparse,
broadcastable arrays with `ij` indexing to avoid allocating full meshes.

For `n=(128, 64, 32, 32)` and `ngc=3`, the proposed shapes are

| Call | First array | Second array |
|---|---|---|
| `grid.centers()` | `(134, 1)` | `(1, 70)` |
| `grid.centers(ghosts=False)` | `(128, 1)` | `(1, 64)` |
| `grid.velocity_centers(ion)` | `(32, 1)` | `(1, 32)` |
| `grid.velocity_centers(ion, ghosts=True)` | `(38, 1)` | `(1, 38)` |

These defaults match current use in spatial initialization and velocity
inflow calculations. A consistent ghost default across both methods is
also worth discussing.

### 5. Diagnostics

| Component | Responsibility |
|---|---|
| `Simulation` | Advance the solver and schedule diagnostics |
| `Diagnostic` | Specify the period, resolve fields and compute derived quantities |
| `Writer` | Manage file paths, pending writes and cleanup |
| `HDF5Writer` | Serialize datasets and attributes in HDF5 |

```python
class Diagnostic:
    def __init__(
        self,
        fields=None,
        period=None,
        *,
        derived=None,
        path="./",
        prefix="output",
        async_write=True,
        format="h5",
    ):
        ...
```

- `fields=None` selects only the supplied derived fields. Reject an empty
  diagnostic to avoid accidentally dumping every 4D distribution.
- `period=None` selects initial and final output only. Otherwise require
  a positive integer and schedule at absolute multiples of the period.
- `derived` maps output names to functions of the simulation. Include every
  entry automatically. Each function returns a spatial array including ghosts.
- `format="h5"` selects `HDF5Writer` through a small writer registry.

Spatial fields and distributions can use different schedules.

```python
def electric_field(sim):
    return np.hypot(sim.get_Ex(), sim.get_Ey())


sim.add_diagnostic(vls.Diagnostic(
    fields=["ni", "ne", "phi"],
    derived={"E": electric_field},
    period=10,
    path="./data",
    prefix="fields",
))

sim.add_diagnostic(vls.Diagnostic(
    fields=["fi", "fe"],
    period=1000,
    path="./data",
    prefix="distribution",
))
```

This example assumes kinetic species named `i` and `e`. The first diagnostic
writes `ni`, `ne`, `phi` and `E` under `VTKHDF/CellData`.

Keep the existing callback interface for monitoring without file output.

```python
def report(sim):
    print(sim.step_index, sim.time, sim.get_phi().max())


sim.add_diagnostic(report, period=100)
```

Reuse the [scheduler](python/vlasolver/simulation.py) so diagnostics due
at the same step share one native diagnostic computation and run in
registration order.

### 6. Writer interface and output format

```python
class Writer:
    def __init__(self, path, prefix="output", async_write=True): ...
    def write(self, step, data, *, attrs=None): ...
    def flush(self): ...
    def close(self): ...


class HDF5Writer(Writer):
    ...
```

Move field extraction out of [HDF5Writer](python/vlasolver/io.py).
Pass prepared data and metadata to the writer. Preserve these properties
of the existing implementation.

- Read simulation state and evaluate derived functions on the simulation
  thread. Only independent snapshots may go to the background thread.
- Stream large 4D distributions one at a time. Finish earlier batches
  before copying the next distribution. Only the last batch needs to overlap
  the next advance.
- Keep at most one pending write per writer. Propagate failures on the next
  write, flush or close.
- Publish the final file only after closing the complete `.h5.part` file.
- Preserve HDF5 dataset names, layout, ghost cells and C-order flattening.

Collect standard metadata automatically, including step, time, dt, grid
counts, ghost width, origin and size. Preserve a way to provide custom
metadata for plotting scripts that read example-specific configuration.
The location of this option on `Diagnostic` or `Simulation` remains open.

Replace the configurable digit count with a minimum width of six digits,
such as `output_000100.h5`. Larger step numbers expand naturally. Update
plotting scripts that currently assume a particular filename width.

### 7. Scheduling and resource lifetime

Let the simulation manage its writers within `vls.session()`. Users can
register diagnostics before initialization without a separate writer
context manager.

```python
sim.add_diagnostic(vls.Diagnostic(fields=["phi"], period=100))
sim.initialize()
sim.run(350)
```

Expected output steps are **0, 100, 200, 300 and 350**.

| Event | Proposed behavior for file diagnostics |
|---|---|
| `initialize()` | Write the initial state |
| Period reached | Write the scheduled state |
| Nonempty `run()` ends with final output enabled | Write the final state once and flush |
| Final step coincides with a scheduled step | Avoid duplicate output |
| `step()` or `advance()` | Trigger periodic output only |
| Session exits | Flush pending writes, report failures and close resources |

Change the default for `run()` to `finalize_output=True`. Preserve the
option to suppress intermediate final snapshots in segmented runs.

```python
sim.run(350, finalize_output=False)
sim.run(650)
```

This should produce the same file steps as one call to `sim.run(1000)`.
Keep explicit `initial` and `final` flags for plain callbacks.

### 8. Package organization

| File | Proposed contents |
|---|---|
| `python/vlasolver/simulation.py` | Simulation, species, session and scheduling |
| `python/vlasolver/grid.py` | NumPy coordinate helpers if implemented in Python |
| `python/vlasolver/diagnostic.py` | Diagnostic configuration, field resolution and derived fields |
| `python/vlasolver/io.py` | Writer, HDF5Writer and asynchronous I/O |
| `python/vlasolver/bc.py` | Existing boundary conditions |
| `python/vlasolver/__init__.py` | Public exports including Diagnostic |
| `bindings/module.cpp` | Expose Grid.center and bind array-only field setters |

Keep `vls.Grid`, `vls.Species`, `vls.Simulation`, `vls.Diagnostic`,
`vls.Poisson1stOrder`, `vls.Poisson2ndOrder` and `vls.session` available
at package level. Keep lower-level writers in `vlasolver.io`.

### 9. Migration and verification

| Current API | Proposed API |
|---|---|
| `sim.set_eta(...)` | `sim.set_surface(...)` |
| `sim.set_eps(...)` | `sim.set_permittivity(...)` |
| `sim.set_phi(...)` | `sim.set_potential(...)` |
| `sim.get_eta()`, `sim.get_phi()`, `sim.get_Ex()` | Keep existing mathematical names |
| `centers(grid, g)` | `grid.centers()` |
| `velocity_centers(p, nvx, nvy)` | `grid.velocity_centers(p)` |
| `HDF5Writer(path, fields, ...)` | `Diagnostic(fields=..., path=...)` |
| `sim.add_diagnostic(writer, period=...)` | `sim.add_diagnostic(diag)` |

Migrate examples, plotting scripts and tests together. Verify round trips
for all four arrays and check that mutating the originals leaves the copied
fields unchanged. Test rejection of scalars, callables, incorrect shapes,
incompatible dtypes and noncontiguous arrays.
Test nonzero origins, ghost cells and species-specific velocity coordinates.
Check both Poisson solvers against the existing two-field setup. Cover
segmented runs, coincident periods, derived fields, asynchronous failures
and session cleanup. Run the existing numerical regression checks and
compare HDF5 datasets and required attributes.

### 10. Decisions to discuss

1. Should spatial coordinates include ghosts by default while velocity
   coordinates exclude them?
2. Should file diagnostics always include initial and final snapshots,
   with `period=None` selecting only those snapshots?
3. Should every entry in `derived` automatically become an output dataset?
4. Should `Simulation` and `session()` own writer startup, flushing and cleanup?

## Remaining tasks

- [x] enhance: don't use common.py, explicitly setup the main.py in each example
