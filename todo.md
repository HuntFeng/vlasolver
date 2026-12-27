- [x] improve boundary condition design

Currently in python we have these boundary conditions
```python
from ._core import (
    AbsorbingWall,
    ElectronInflowScale,
    Periodic,
    PrescribedInflow,
    QuarterDomain,
    ReflectingY,
    ZeroInflow,
)
```

## Proposed Python API

Use a `boundary_conditions` dictionary on both `Grid` and `Species`.
`Simulation` registers the domain BCs automatically during setup.

| Owner | Domain boundary conditions |
| --- | --- |
| `Grid` | `bc.Dirichlet(value)`, `bc.Neumann(gradient)`, `bc.Symmetric()`, `bc.Periodic()` |
| Each `Species` | `bc.Injecting(profile=...)`, `bc.Open()`, `bc.Absorbing()`, `bc.Reflecting()`, `bc.Periodic()` |

- Use `x_low`, `x_high`, `y_low`, or `y_high` for individual faces. Use `x` or `y` for both faces of an axis.
- Reject overlapping axis and face specifications, unpaired periodic faces, and BCs invalid for the owner.
- Accept lowercase strings for parameterless BCs and zero-valued defaults.
  For example, `"neumann"` means `bc.Neumann(0.0)`.
- `bc.Injecting(profile=...)` accepts a NumPy array or a function of `(x, y, vx, vy)`
  evaluated at setup using that species' velocity grid.

At `x_low`, ions are injected and electrons have an open boundary.
Both species use absorbing BCs on the other three faces.

```python
from vlasolver import bc

grid = Grid(
    number_of_cells=[128, 512],
    lower_bound=[0.0, -1.0e-3],
    upper_bound=[5.0e-4, 1.0e-3],
    boundary_conditions={
        "x_low": bc.Dirichlet(0.0),
        "x_high": bc.Neumann(0.0),
        "y": "neumann",
    },
)

walls = {"x_high": "absorbing", "y": "absorbing"}

ions = Species(
    name="ion",
    boundary_conditions={
        **walls,
        "x_low": bc.Injecting(profile=ion_inflow),
    },
    **ion_params,
)
electrons = Species(
    name="electron",
    boundary_conditions={**walls, "x_low": "open"},
    **electron_params,
)

sim = Simulation(grid, species=[ions, electrons])
```

## Poisson boundary values

Support constant, precomputed, spatially varying, and time-dependent Dirichlet values.

```python
bc.Dirichlet(-10.0)
bc.Dirichlet(phi_boundary)
bc.Dirichlet(lambda x, y: -10 * np.cos(2 * np.pi * x / L))
bc.Dirichlet(lambda x, y, t: V0 * np.sin(omega * t))
```

Evaluate static profiles once at setup. Refresh time-dependent values in
`poisson_bc_map` before each relevant Poisson solve.

## Immersed objects

Give `ImmersedObject` three public arguments. Start with fixed-potential,
absorbing surfaces. Register objects through `Simulation` during setup.

```python
wall = ImmersedObject(
    geometry=eta,
    potential_bc=bc.Dirichlet(-5.0),
    particle_bc=bc.Absorbing(),
)

sim = Simulation(grid, species=[ions, electrons], objects=[wall])
```

- `geometry` accepts a level-set array or a callable `(x, y) -> eta`, including
  reusable shapes. Positive values indicate plasma, negative values indicate
  solid, and zero marks the surface. Normals point into the plasma.
- `potential_bc` sets the object's electrostatic condition independently of
  the domain faces. Use `bc.Dirichlet(value)` for a prescribed potential or
  `bc.Dielectric` for a dielectric with evolving surface charge.
- `particle_bc` accepts one condition for all species or a dictionary keyed
  by species name. This lets the same surface absorb one species and reflect
  another once immersed reflection is supported.

### Surface charge accumulation

Configure charge accumulation through the dielectric BC. The simulation
owns the evolving charge density for each object.

```python
wall = ImmersedObject(
    geometry=eta,
    potential_bc=bc.Dielectric(
        permittivity=1000.0,
        surface_charge=bc.LocalCharge(sigma0=0.0),
    ),
    particle_bc=bc.Absorbing(),
)

sim = Simulation(grid, species=[ions, electrons], objects=[wall])
sim.add_diagnostic(Diagnostic(fields=["phi", "ne", "ni", "sigma"], period=100))
sim.initialize()
sigma = sim.get_surface_charge(wall)
```

- `bc.UniformCharge(sigma0)` evolves one density using the area-averaged net
  current density over the object's surface. Generalize the planar `SurfaceCharge` model.
- `bc.LocalCharge(sigma0)` evolves density at each surface location using the
  local net current density. Generalize `CylinderCharge` beyond angular bins.
- Uniform charge density does not enforce an equipotential surface. Reserve
  floating conductors for a separate future electrostatic model.

The particle BC computes net current density into the object from all species,
accounting for both incident and outgoing particles. The dielectric BC uses
that current to advance surface charge, sets the object's permittivity, and
supplies the latest charge to the Poisson jump conditions before each solve.
Prescribed potentials require no charge evolution. Keep hook scheduling and
`deposit_at_solve` internal.

## Implementation tasks

- [x] Preserve `Symmetric` as even reflection. The current zero-Neumann stencil differs.
- [x] Define the sign and units of the Neumann gradient. Standardize grid-spacing
      factors across both Poisson solvers and test nonzero gradients on low and high faces.
- [x] Generalize `ReflectingY` to reflect the velocity component normal to each face.
- [x] Replace `QuarterDomain` with symmetric potential and reflecting particle BCs
      on the low faces, plus Dirichlet profiles and injection on the high faces.
      Test corner precedence and outgoing distributions against the existing implementation.
- [x] Connect `ImmersedObject` to level-set setup, Poisson BCs, and immersed
      ghost reconstruction. Test the rough wall where it intersects a domain
      face and preserve the existing `object_on_y_low` behavior.
- [x] Test that the change in total surface charge equals the time-integrated
      net current for both models. Initialization, repeated BC application,
      and Poisson solves alone must leave charge unchanged.
- [x] Expose per-object charge through `sim.get_surface_charge(wall)` and
      preserve object identity in `sigma` diagnostics.

## Future internal design only — secondary emission

Defer secondary emission. Keep it out of the public constructor, Python
bindings, and user examples until the feature is implemented.

- Preserve access to incident distributions for all species at each surface
  location before writing outgoing values. An ion impact can produce electrons.
- Keep emission independent of absorption and reflection. A future model can
  weight incident flux by a yield that depends on impact energy and angle,
  then normalize the outgoing distribution on the emitted species' velocity
  grid to match that flux.
- Pass the combined outgoing distribution into immersed ghost reconstruction.
  The current `extrapolate_ib()` overwrites ghost values after particle hooks.
- Use the same incident and outgoing fluxes for surface charge balance.
  Integrate over transport substeps only. Initialization and repeated BC
  refreshes must not accumulate charge.
