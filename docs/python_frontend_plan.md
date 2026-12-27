# Vlasolver: Python Front End and Generic World Plan

Status: proposal / learning guide, being implemented (progress in `checklist.md`).
All C++ in this document is a **draft sketch**. It has not been compiled. Treat it as a
starting point to reason about, not code to paste.

Decisions made after the first draft:

- **The species count and the electron model are runtime values, not template parameters.**
  Users must be able to run any valid physics (2 species with Boltzmann electrons, 3 kinetic
  species, ...) without rebuilding the library, and compiling a fixed menu of `<N, EM>`
  variants is awkward. Per-species data lives in a species table (Section 3.2). As a result
  `State`, `Simulation`, `Hook`, and the solvers are ordinary, non-template classes.
- **All species share one spatial grid.** `Grid` holds only what every species shares; each
  species has its own velocity grid in the species table. The old per-species x/y origin and
  size in `Grid::set_grid` is dropped.
- **Python schedules diagnostics and owns file I/O.** Register ordinary callables with
  `sim.add_diagnostic()`. The C++ core computes derived fields and exposes NumPy copies.
  An optional `HDF5Writer` uses h5py. HighFive stays confined to legacy examples.
- **Build natively** on workstations, in CI and on HPC. Use native Ubuntu CI and
  local GPU regression tests to validate the migration (Section 6).
- **AMR and multi-GPU are deferred.** The only requirement for now is that the design does not
  block them (Section 8).

---

## 0. Goals and audiences

| Audience | Wants | Touches |
|---|---|---|
| **Users** (group 1) | Install once, write a Python script, run `python main.py` / `srun python main.py` | Python only (plus rare C++ plugins) |
| **Developers** (group 2: you, future contributors) | Improve numerics, add AMR, multi-GPU | `include/`, `src/`, `bindings/`, tests |

Pain points being removed:

1. Every example must be compiled -> examples become Python scripts. The solver is compiled once.
2. C++ entry point -> Python entry point. Config, IC generation and plotting share one `config.py`.
3. Troublesome install -> native uv/pip source installs and later CPU wheels (Section 7).

The key decision: **users no longer subclass `World` in C++.** The CRTP `World<Derived, N, EM>`
is replaced by a concrete, generic simulation object plus runtime-pluggable components.

---

## 1. Original design before Phase 1

Original structure (`include/world.hpp`):

```
World<WorldType, N, EM>            N  = number of kinetic species (not spatial dimension)
   |                               EM = ElectronModel::Kinetic / Boltzmann
   +-- data: f, n, rho, phi, E, normal, eta, eps_p, eps_m, jump_a, jump_b, poisson_bc_map, ...
   +-- solver scratch: flux, flux_1st, df
   +-- CRTP hooks (static_cast<WorldType*>(this)->...):
         construct_surface, construct_permittivity, initialize_distribution,
         particle_boundary_conditions, potential_boundary_conditions,
         poisson_jump_conditions, compute_diagnostics

Vlasolver<World, PoissonSolver>    owns the time loop (solve(), advance())
PoissonSolver1stOrder<World>       calls world.potential_boundary_conditions() and
PoissonSolver2ndOrder<World>         world.poisson_jump_conditions() itself
Writer<World>
```

Every class is templated on the user's `WorldType`, so the whole solver is re-instantiated
for every example. That is the compile-per-example problem in one sentence.

Things worth noticing that the new design fixes:

- **Mixed responsibilities.** `World` holds physics state, solver scratch (`flux`, `df`), time
  control (`total_steps`, `diag_steps`) and user callbacks.
- **Hidden call frequency.** `PoissonSolver1stOrder::solve()` calls
  `world.potential_boundary_conditions()` on *every Gauss-Seidel iteration*. That is why
  `sheath_kinetic` needs the `if (current_step == last_step) return;` guard before
  accumulating `sigma_w`. The hook's name says "set potential BCs" but it is really being used
  as "once per step, update surface charge". The new design makes stages explicit.
- **Repeated patterns across examples.** Every example writes the same if/else ladders:
  zero-inflow on a side, absorbing immersed wall (`eta < 0 && v.n > 0`), Maxwellian inflow,
  periodic copy, Poisson BC per side + object. `sheath_kinetic` and `sheath_oml` both
  accumulate surface charge from the wall flux. These should be library components.

---

## 2. Target architecture

```
                    Python (user)                                   C++ (compiled once)
  ------------------------------------------------   ---------------------------------------------
  config.py   (dataclass, shared by all scripts)
  main.py     -> vlasolver.Simulation(...)  ------>  Simulation   (concrete, no CRTP, no templates)
                 .set_f / .set_eta (numpy)                 |-- State        pure data + species table
                 .add(bc.ZeroInflow(...))                  |-- Vlasolver    numerics + scratch
                 .add(bc.MaxwellianInflow(...))            |-- PoissonSolverBase (virtual)
                 .add(SurfaceCharge(...))                  |-- Hooks per Stage   (virtual, host side)
                 .add_diagnostic(callback, period=...)
                 .run(n) ------------------------->  advance(n) between diagnostic steps
                 callbacks(sim) <------------------  compute_diagnostics() and field getters
                 HDF5Writer -> io.py (optional h5py)
  plottings.py -> reads h5 + config attrs
                                                     libvlasolver (ordinary compiled sources)
                                                     + _core (nanobind module)
```

Principles:

1. **State is data, behaviour is components.** `State` holds fields only. BCs, ICs, surface
   charge and diagnostics are objects that act on a `State`.
2. **Runtime polymorphism at the host level only.** Hooks are virtual classes whose `apply()`
   runs on the host and launches Kokkos kernels. Virtual dispatch never happens inside a
   kernel. Cost: one virtual call per hook per step, which is negligible.
3. **No compile-time physics choices.** The species count and electron model are runtime
   values in `State`. Kernels loop over a captured `nspecies` and branch on a captured
   `boltzmann` flag. Every thread takes the same path, so the cost is negligible next to the
   velocity-space work. The library is compiled once and supports every combination.
4. **Explicit stages.** The simulation calls hooks at named points of the step, exactly once
   each, so no hook needs a "did time advance?" guard.

---

## 3. Draft: core C++ types

### 3.1 Suggested file layout (developer side)

```
include/vlasolver/
    grid.hpp            refactor: no template; spatial grid + shared velocity cell counts
    species.hpp         NEW  SpeciesParams (m, q, T, velocity grid)
    state.hpp           NEW  State
    hook.hpp            NEW  Stage, Hook
    simulation.hpp      NEW  Simulation
    bc/particle.hpp     NEW  built-in particle BCs
    bc/potential.hpp    NEW  built-in potential BC spec
    physics/surface_charge.hpp  NEW
    vlasov.hpp          refactor: Vlasolver, owns flux/flux_1st/df
    poisson.hpp         refactor: PoissonSolverBase with virtual solve()
    poisson_1st_order.hpp, poisson_2nd_order.hpp
src/
    *.cpp               NEW  implementations moved out of the headers -> libvlasolver.so
bindings/
    module.cpp          NEW  nanobind module vlasolver._core
python/vlasolver/
    __init__.py, simulation.py, bc.py, config.py, io.py
tests/
    cpp/  (Catch2)      python/ (pytest regression)
```

Moving headers under `include/vlasolver/` avoids name clashes (`grid.hpp` is a common name)
once other projects `#include` your headers.

### 3.2 `Grid`, species table and `State`: pure data

```cpp
// include/vlasolver/grid.hpp  (DRAFT)
// Shared by all species: cell counts (incl. the velocity counts nvx, nvy, because f is one
// array), ghost width, and the spatial origin/size. Small and trivially copyable.
struct Grid {
    int ngc;
    Kokkos::Array<int, 4> ncells;            // nx, ny, nvx, nvy including ghosts
    Kokkos::Array<int, 4> ncells_interior;
    Kokkos::Array<double, 2> origin, size;   // spatial only
    double dx, dy;

    Grid(Kokkos::Array<int, 4> ncells_interior, int ngc,
         Kokkos::Array<double, 2> origin, Kokkos::Array<double, 2> size);
    KOKKOS_INLINE_FUNCTION Kokkos::Array<double, 2> center(int i, int j) const;
};
```

```cpp
// include/vlasolver/species.hpp  (DRAFT)
// One entry per kinetic species. Plain data, so it can be read inside kernels.
struct SpeciesParams {
    double m = 1.0, q = 1.0, T = 1.0;
    double vx0 = 0.0, vy0 = 0.0;   // velocity grid origin (lower edge of the first interior cell)
    double dvx = 1.0, dvy = 1.0;   // velocity cell size

    KOKKOS_INLINE_FUNCTION double vx(int iv, int ngc) const;   // cell-centre velocity
    KOKKOS_INLINE_FUNCTION double vy(int jv, int ngc) const;
};
```

```cpp
// include/vlasolver/state.hpp  (DRAFT)
#pragma once
#include "grid.hpp"
#include "species.hpp"
#include "poisson.hpp"   // PoissonBCPair
#include <Kokkos_Core.hpp>
#include <map>
#include <string>
#include <vector>

enum class ElectronModel { Kinetic, Boltzmann };

struct State {
    // Held BY VALUE. Grid is small and trivially copyable, so kernels can capture it
    // directly. (The old World held `Grid&`, which only worked in kernels because
    // `auto& grid = this->grid;` followed by a by-copy capture copies the referent.)
    Grid grid;

    // runtime physics choices
    int nspecies;
    ElectronModel electron_model;

    // species table: device copy for kernels, host copy for host code, kept in sync by
    // set_species() (the only writer)
    Kokkos::View<SpeciesParams*> species;
    Kokkos::View<SpeciesParams*>::HostMirror species_h;
    std::vector<std::string> species_names;   // "e", "i" -> datasets ne/ni, fe/fi

    // physics fields
    Kokkos::View<double*****> f;          // (nx, ny, nvx, nvy, nspecies)
    Kokkos::View<double***>   n;          // (nx, ny, nspecies)
    Kokkos::View<double**>    rho, phi;   // (nx, ny)
    Kokkos::View<double***>   E;          // (nx, ny, 2)
    Kokkos::View<double***>   normal;     // (nx, ny, 2), derived from eta
    Kokkos::View<double**>    eta;        // level set, > 0 plasma, < 0 object
    Kokkos::View<double**>    eps_p, eps_m;
    Kokkos::View<double**>    jump_a, jump_b;
    Kokkos::View<PoissonBCPair**> poisson_bc_map;

    // time: `step` is 0 after initialize() and k after the k-th step. While step k is in
    // progress, hooks already see step == k and `time` is still the start-of-step time.
    double time  = 0.0;
    double dt    = 0.0;
    size_t step  = 0;

    // named 2D diagnostics published by hooks (replaces World::extra_fields)
    std::map<std::string, Kokkos::View<double**>> diagnostics;

    State(const Grid& g, int nspecies, ElectronModel em);   // allocates and zero-fills, eps = 1
    void set_species(int sp, const std::string& name, double m, double q, double T,
                     Kokkos::Array<double, 2> v_origin, Kokkos::Array<double, 2> v_size);
    void update_normals();              // body of the old construct_normal_field()
};
```

Using the species table:

```cpp
// in a kernel: copy the View handle (cheap), never the State
auto species = s.species;  const int nsp = s.nspecies;
const bool boltzmann = s.electron_model == ElectronModel::Boltzmann;
Kokkos::parallel_for(policy, KOKKOS_LAMBDA(int i, int j) {
    for (int sp = 0; sp < nsp; ++sp) {
        const SpeciesParams p = species(sp);
        ... p.q * density ... p.vy(jv, ngc) ...
    }
    if (boltzmann) rho(i, j) -= Kokkos::exp(phi(i, j));
});

// on the host (CFL warnings, flux sums)
const auto& p = s.species_h(sp);
```

What moved out of `World`:

| Old member | New home | Why |
|---|---|---|
| `flux`, `flux_1st`, `df` | `Vlasolver` private | solver scratch, not physics |
| `total_time`, `total_steps`, `diag_steps` | Python driver and scheduler | register output periods independently |
| `current_step` | `State::step` | still needed by hooks |
| `extra_fields` + `compute_diagnostics()` | `State::diagnostics` + `Stage::Diagnostics` hooks | same idea, no CRTP |
| `m`, `q`, `T` (`Kokkos::Array<double, N>`) | `State::species` table | runtime species count |
| per-species origin/size in `Grid` | spatial part in `Grid`, velocity part in `SpeciesParams` | one shared spatial grid |
| CRTP hooks | `Hook` objects (3.3) | runtime pluggable |

### 3.3 Hooks and stages

```cpp
// include/vlasolver/hook.hpp  (DRAFT)
#pragma once
#include "state.hpp"
#include <string>

// Points in the simulation where hooks run. Each stage runs ONCE per occurrence;
// there is no hidden per-iteration call.
enum class Stage {
    Setup,          // once in Simulation::initialize(): geometry, permittivity, initial f/phi
    ParticleBC,     // after every PFC sub-step, before IB extrapolation (3x per step today)
    PotentialBC,    // once before each Poisson solve: fill state.poisson_bc_map
    JumpConditions, // once before each Poisson solve: fill state.jump_a / jump_b
    StepBegin,      // once at the start of step()
    StepEnd,        // once at the end of step(), after the final charge density
    Diagnostics,    // once per scheduled step, populate state.diagnostics
};

class Hook {
  public:
    virtual ~Hook() = default;

    // Runs on the HOST. Implementations launch Kokkos kernels.
    virtual void apply(State& s) = 0;

    // Optional: called once from Simulation::initialize(), e.g. to allocate views or
    // precompute masks once the grid is known.
    virtual void setup(State& /*s*/) {}

    virtual std::string name() const { return "hook"; }
};
```

Hook ordering within a stage is the registration order. Later hooks overwrite earlier ones
in overlapping cells. Note this is **not identical** to today's `if / else if` priority
ladders. Today the first matching branch wins; with a list, the last writer wins. When
porting, register hooks in *reverse* priority, or keep the regions disjoint (they mostly are).
The regression test (Section 6) is what proves equivalence.

**Critical GPU rule for writing hooks.** Hook classes have a vtable. Never use
`KOKKOS_CLASS_LAMBDA` (which captures `*this`) inside a hook's `apply()`: that copies a
polymorphic object to the device. Copy what you need into locals and use `KOKKOS_LAMBDA`:

```cpp
void apply(State& s) override {
    auto f    = s.f;          // View copy = cheap handle copy
    auto grid = s.grid;       // by value
    int  side = side_;        // copy members you need
    Kokkos::parallel_for(..., KOKKOS_LAMBDA(int i, int j, int iv, int jv) { ... });
}
```

### 3.4 Built-in particle BCs (covers every current example)

From reading `sheath`, `sheath_kinetic`, `sheath_rough_wall`, `sheath_oml`, `cylinder`, `star`,
every particle BC is a combination of these:

```cpp
// include/vlasolver/bc/particle.hpp  (DRAFT)
enum class Side { XLow, XHigh, YLow, YHigh };

// f = 0 in the ghost cells of `side` for velocities pointing into the domain.
class ZeroInflow : public Hook {
  public:
    ZeroInflow(Side side, int species = -1);   // -1 = all species
    void apply(State& s) override;
};

// Copy f between opposite ghost layers (today's two deep_copy subviews).
class Periodic : public Hook {
  public:
    explicit Periodic(int axis);               // 0 = x, 1 = y
    void apply(State& s) override;
};

// Immersed wall absorbs: f = 0 where eta < 0 and v . normal > 0.
class AbsorbingWall : public Hook {
  public:
    explicit AbsorbingWall(int species = -1);
    void apply(State& s) override;
};

// Prescribed inflow distribution in the ghost cells of `side`.
// The profile is a device View with shape (ngc_cells_along_side..., nvx, nvy) built ONCE
// from numpy in Python, so the user can write any formula without C++.
class PrescribedInflow : public Hook {
  public:
    PrescribedInflow(Side side, int species, Kokkos::View<double****> f_ghost);
    // Optional runtime scale: multiplies f_ghost by a scalar the user may update each
    // step (e.g. from Python at Stage::StepEnd).
    void set_scale(double s) { scale_ = s; }
    void apply(State& s) override;
  private:
    double scale_ = 1.0;
};
```

`sheath_kinetic`'s injection scaling `ne = n_i / n_e` at the top row is the one case that is
state dependent per column. Two options:

- **Expression hook (tier 2, Section 5)**: `"f0 * n[i, ny-ngc-1, 1] / n[i, ny-ngc-1, 0]"`.
- **Small built-in**: `QuasiNeutralInflowScale(side, electron_species, ion_species)` that
  multiplies a `PrescribedInflow` column-wise. It is a FIXME in your code today anyway, so it
  may not be worth generalising yet.

### 3.5 Potential BCs as a spec, not a kernel

All examples build `poisson_bc_map` from "one BC per side + one for the object + None inside".
Make that declarative:

```cpp
// include/vlasolver/bc/potential.hpp  (DRAFT)
struct SideBC   { PoissonBCType type = PoissonBCType::Neumann; double value = 0.0; };

struct PotentialBCSpec {
    SideBC x_low, x_high, y_low, y_high;
    bool   object_dirichlet = false;   // eta <= 0 cells become Dirichlet(object_value)
    double object_value     = 0.0;
    // Precedence when regions overlap (corners, object touching a side): explicit list
    // instead of the implicit if/else order of today's examples.
    std::array<int, 5> precedence = {0, 1, 2, 3, 4}; // xl, xh, yl, yh, object
};

class PotentialBC : public Hook {
  public:
    explicit PotentialBC(PotentialBCSpec spec);
    void set_object_value(double v);   // time-dependent wall potential
    void apply(State& s) override;  // fills s.poisson_bc_map
};
```

Precedence matters. `sheath_rough_wall` checks the object *before* the bottom side, while
`cylinder` checks the sides before the object. Making it explicit removes that subtle,
example-specific ordering.

### 3.6 Surface charge as a reusable component

`sheath_kinetic` and `sheath_oml` both integrate the wall-normal particle flux into a surface
charge and feed it to `jump_b`. That is physics, so put it in the library:

```cpp
// include/vlasolver/physics/surface_charge.hpp  (DRAFT)
class SurfaceCharge : public Hook {
  public:
    // Register at Stage::StepEnd (accumulate) AND Stage::JumpConditions (publish).
    // Or split into two hooks sharing state via shared_ptr. Shown as one for brevity.
    explicit SurfaceCharge(double sigma0, bool uniform_1d = true);
    void apply(State& s) override;
    double sigma() const;              // exposed to Python for logging
  private:
    double sigma_;
    bool   uniform_1d_;                // today: divide by nx_interior (1D problem)
};
```

Accumulating at `StepEnd` happens exactly once per step, which removes the
`last_step` guard hack.

### 3.7 Poisson solver: runtime selection

```cpp
// include/vlasolver/poisson.hpp  (DRAFT)
class PoissonSolverBase {
  public:
    virtual ~PoissonSolverBase() = default;
    // Contract: s.poisson_bc_map, s.jump_a, s.jump_b are ALREADY filled by the
    // Simulation (Stage::PotentialBC / JumpConditions). The solver only reads them.
    virtual void solve(State& s) = 0;
    virtual void compute_electric_field(State& s) = 0;
};

class PoissonSolver1stOrder : public PoissonSolverBase { /* tol, max_iter, omega */ };
class PoissonSolver2ndOrder : public PoissonSolverBase { /* ... */ };
```

Both solvers use `KOKKOS_CLASS_LAMBDA` and device member functions heavily. A class with a
vtable must not be copied into a kernel (CUDA does not allow objects with virtual functions as
kernel arguments), so each solver keeps its numerics in a non-polymorphic implementation class
and the `PoissonSolverBase` subclass is a thin wrapper that owns it.

Required behaviour change in `PoissonSolver1stOrder::solve()`: stop calling
`world.potential_boundary_conditions()` inside the iteration loop. Keep calling the solver's
own `apply_boundary_conditions()` (which refreshes ghost values from the map) each iteration.
The *map* only needs filling once per solve.

### 3.8 `Simulation`: the generic world

```cpp
// include/vlasolver/simulation.hpp  (DRAFT)
#pragma once
#include "hook.hpp"
#include "poisson.hpp"
#include "vlasov.hpp"
#include <map>
#include <memory>
#include <vector>

class Simulation {
  public:
    using StateT = State;
    using HookT  = Hook;

    Simulation(const Grid& grid, int nspecies, ElectronModel em)
        : state_(grid, nspecies, em), vlasov_(state_) {}

    StateT& state() { return state_; }

    void add_hook(Stage stage, std::shared_ptr<HookT> hook) {
        hooks_[stage].push_back(std::move(hook));
    }
    void set_poisson_solver(std::unique_ptr<PoissonSolverBase> p) { poisson_ = std::move(p); }

    // Call after the user has set eta, eps, f (from Python) and registered hooks.
    void initialize() {
        for (auto& [stage, list] : hooks_)
            for (auto& h : list) h->setup(state_);
        run(Stage::Setup);
        state_.update_normals();               // eta may have been set in Setup or from Python
        vlasov_.build_ghost_reconstruction();  // depends on eta, so must come after
        run(Stage::ParticleBC);
        vlasov_.extrapolate_ib();
        vlasov_.compute_charge_density();
        solve_fields();
    }

    // One Strang-split step; same sequence as today's Vlasolver::advance().
    // `step` is incremented first, so hooks inside step k see step == k (matches the old
    // World::current_step); `time` is advanced at the end.
    void step() {
        state_.step += 1;
        run(Stage::StepBegin);
        const double dt = state_.dt;

        vlasov_.space_update(dt / 2);
        apply_particle_bc();
        vlasov_.compute_charge_density();
        solve_fields();

        vlasov_.velocity_update(dt);
        apply_particle_bc();

        vlasov_.space_update(dt / 2);
        apply_particle_bc();
        vlasov_.compute_charge_density();

        state_.time += dt;
        run(Stage::StepEnd);
    }

    void advance(size_t nsteps) { for (size_t k = 0; k < nsteps; ++k) step(); }

    void compute_diagnostics() { run(Stage::Diagnostics); }

  private:
    void run(Stage s) {
        auto it = hooks_.find(s);
        if (it == hooks_.end()) return;
        for (auto& h : it->second) h->apply(state_);
    }
    void apply_particle_bc() { run(Stage::ParticleBC); vlasov_.extrapolate_ib(); }
    void solve_fields() {
        run(Stage::PotentialBC);
        run(Stage::JumpConditions);
        poisson_->solve(state_);
        poisson_->compute_electric_field(state_);
    }

    StateT state_;
    Vlasolver vlasov_;                         // owns flux/flux_1st/df, ghost tables
    std::unique_ptr<PoissonSolverBase> poisson_;
    std::map<Stage, std::vector<std::shared_ptr<HookT>>> hooks_;
};
```

Note on `Vlasolver`: it becomes a numerics engine with public `space_update`,
`velocity_update`, `extrapolate_ib`, `compute_charge_density`, `build_ghost_reconstruction`.
The time loop leaves `Vlasolver::solve()` and moves to Python. `Simulation::step()` is the
single place the splitting sequence lives.

Until Phase 4, the unported C++ examples still use the CRTP `World` (which derives from
`State`). A small legacy adapter runs them through `Simulation`: it registers the `World`
methods as hooks and keeps the old output schedule and file names.

### 3.9 Compiled library: why no per-example compile is needed

Nothing in the library depends on a user type or on the species count, so the implementations
move out of the headers into ordinary source files and are compiled once into
`libvlasolver`:

```
src/state.cpp  src/vlasov.cpp  src/simulation.cpp
src/poisson_1st_order.cpp  src/poisson_2nd_order.cpp
src/bc/particle.cpp  src/bc/potential.cpp  src/physics/surface_charge.cpp
```

Headers keep declarations and the small `KOKKOS_INLINE_FUNCTION` helpers that kernels need
(`Grid::center`, `SpeciesParams::vx`, ...). With CUDA, the kernels live in these `.cpp` files
compiled through `nvcc_wrapper`; that is normal for Kokkos projects. A new species count or
electron model needs no rebuild at all.

---

## 4. Draft: Python layer

### 4.1 Bindings (nanobind)

```cpp
// bindings/module.cpp  (DRAFT)
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/trampoline.h>
#include "vlasolver/simulation.hpp"
namespace nb = nanobind;

// Lets Python subclass Hook (tier 1.5: host-side Python callbacks once per stage).
struct PyHook : Hook {
    NB_TRAMPOLINE(Hook, 1);
    void apply(State& s) override {
        nb::gil_scoped_acquire gil;    // step() releases the GIL; re-acquire for Python code
        NB_OVERRIDE_PURE(apply, s);
    }
};

// numpy (C order, host) -> Kokkos View (device). One explicit copy; handles LayoutLeft on CUDA.
template <typename View, typename Arr>
void copy_in(View& v, Arr a) {
    auto h = Kokkos::create_mirror_view(v);
    // TODO: check a.shape() == v extents; loop with C-order indexing into h(i, j, ...)
    Kokkos::deep_copy(v, h);
}

void bind_simulation(nb::module_& m) {
    using Sim = Simulation;
    nb::class_<Sim>(m, "Simulation")
        .def(nb::init<const Grid&, int, ElectronModel>())
        .def("set_species", &Sim::set_species)   // name, m, q, T, v_origin, v_size
        .def("set_eta", [](Sim& s, nb::ndarray<const double, nb::ndim<2>, nb::c_contig> a) {
            copy_in(s.state().eta, a); })
        .def("set_f", /* species, 4D array */ ...)
        .def("get_phi", /* returns numpy copy */ ...)
        .def("add_hook", &Sim::add_hook)
        .def("initialize", &Sim::initialize, nb::call_guard<nb::gil_scoped_release>())
        .def("step",       &Sim::step,       nb::call_guard<nb::gil_scoped_release>())
        .def("advance",    &Sim::advance,    nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("step_index", [](Sim& s) { return s.state().step; })
        .def_prop_ro("time", [](Sim& s) { return s.state().time; })
        .def("compute_diagnostics", &Sim::compute_diagnostics);
    // ... bind Hook with PyHook trampoline, and each built-in BC class
}

NB_MODULE(_core, m) {
    m.def("initialize", [] { Kokkos::initialize(); });
    m.def("finalize",   [] { Kokkos::finalize(); });
    m.def("is_initialized", [] { return Kokkos::is_initialized(); });
    nb::enum_<ElectronModel>(m, "ElectronModel")
        .value("Kinetic", ElectronModel::Kinetic)
        .value("Boltzmann", ElectronModel::Boltzmann);
    bind_simulation(m);
}
```

### 4.2 Pythonic wrapper

```python
# python/vlasolver/simulation.py  (DRAFT)
from contextlib import contextmanager
from dataclasses import dataclass
from . import _core

@contextmanager
def session():
    """Kokkos lifetime. Every Simulation must be destroyed before finalize()."""
    _core.initialize()
    try:
        yield
    finally:
        import gc; gc.collect()       # drop Views held by Python objects first
        _core.finalize()

@dataclass
class Species:
    name: str
    m: float
    q: float
    T: float
    v_origin: tuple[float, float]     # velocity grid lower corner (vx, vy)
    v_size: tuple[float, float]       # velocity grid extent (Lvx, Lvy)

class Simulation:
    def __init__(self, grid, species, electrons="kinetic"):
        em = {"kinetic": _core.ElectronModel.Kinetic,
              "boltzmann": _core.ElectronModel.Boltzmann}[electrons.lower()]
        sim = _core.Simulation(grid, len(species), em)     # any species count
        for sp, s in enumerate(species):
            sim.set_species(sp, s.name, s.m, s.q, s.T, s.v_origin, s.v_size)
        self._sim = sim
        self._diagnostics = []

    def add_diagnostic(self, callback, *, period, initial=False, final=False):
        if type(period) is not int or period <= 0:
            raise ValueError("period must be a positive integer")
        self._diagnostics.append((callback, period, initial, final))

    def _dispatch(self, due):
        if due:
            self._sim.compute_diagnostics()
            for callback in due:
                callback(self)

    def initialize(self):
        self._sim.initialize()
        self._dispatch([cb for cb, _, initial, _ in self._diagnostics if initial])

    def run(self, nsteps, *, finalize_output=False):
        stop = self.step_index + nsteps
        while self.step_index < stop:
            k = self.step_index
            next_due = ((k // p + 1) * p for _, p, _, _ in self._diagnostics)
            end = min(stop, min(next_due, default=stop))
            self._sim.advance(end - k)
            self._dispatch([cb for cb, p, _, final in self._diagnostics
                            if end % p == 0 or (final and finalize_output and end == stop)])

    # Forward step_index, time, field getters and other solver properties to self._sim.
```

#### Diagnostic scheduling

Register a function or callable object taking `sim`. The registration owns the period, so
the same API works for a logger, a custom NumPy analysis or a file writer. These callbacks
observe completed states in Python and need no C++ hook subclass. Use solver hooks for
physics updates within a step.

- Register before initialization for `initial=True` to observe step zero. Positive periods
  count absolute completed steps, even across consecutive calls to `run(nsteps)`.
- Use `final=True` for diagnostics that need the last state even between periods. Pass
  `finalize_output=True` on the last run segment only. A periodic and final event at the
  same step invoke each registration once. A zero-length run emits nothing.
- Run C++ `Stage::Diagnostics` once before all callbacks due at a step. Call them in
  registration order with the GIL held. Expose read-only `sim.step_index` and `sim.time`.
  Each callback chooses which arrays to fetch. No callback implies no host field copies.
- Public Python `step()` and `advance(n)` delegate to `run(1)` and `run(n)` respectively.
  Only the scheduler calls the raw C++ `advance`. With no diagnostics, a positive run takes
  one native call. For periods 4 and 6, a 13-step run visits 4, 6, 8 and 12, then advances
  to 13. Step 12 shares one computation across both callbacks.

### 4.3 What `examples/sheath_kinetic/` becomes

```python
# examples/sheath_kinetic/config.py
from dataclasses import dataclass, field, asdict
import math

@dataclass
class Config:
    nx: int = 10; ny: int = 125; nvx: int = 30; nvy: int = 110; ngc: int = 3
    Lx: float = 20.0; Ly: float = 20.0
    me: float = 1.0; mi: float = 2 * 1836.0; Te: float = 1.0; Ti: float = 0.1
    y_wall: float = 2.5; shape_factor: float = 2.5
    eps_plasma: float = 1.0; eps_wall: float = 4.0
    dt: float = 5e-2; total_steps: int = 30000; diag_steps: int = 300
    out_dir: str = "data/sheath_kinetic"

    @property
    def v_th_e(self): return math.sqrt(self.Te / self.me)
    @property
    def v_th_i(self): return math.sqrt(self.Ti / self.mi)
    @property
    def u0(self):     return math.sqrt(self.Te / self.mi)
    @property
    def phi_w(self):  return -math.log(math.sqrt(self.mi / (2 * math.pi * self.me)))
```

```python
# examples/sheath_kinetic/main.py
import numpy as np
import vlasolver as vls
from vlasolver import bc
from vlasolver.io import HDF5Writer
from config import Config

cfg = Config()

with vls.session():
    # one spatial grid shared by all species; velocity grids belong to the species
    grid = vls.Grid(n=(cfg.nx, cfg.ny, cfg.nvx, cfg.nvy), ngc=cfg.ngc,
                    origin=(0.0, 0.0), size=(cfg.Lx, cfg.Ly))

    vte, vti = cfg.v_th_e, cfg.v_th_i
    sim = vls.Simulation(grid, electrons="kinetic", species=[
        vls.Species("e", m=cfg.me, q=-1.0, T=cfg.Te,
                    v_origin=(-4 * vte, -5 * vte), v_size=(8 * vte, 10 * vte)),
        vls.Species("i", m=cfg.mi, q=+1.0, T=cfg.Ti,
                    v_origin=(-4 * vti, -15 * vti), v_size=(8 * vti, 16 * vti)),
    ])
    sim.dt = cfg.dt

    # geometry and ICs: plain numpy, evaluated on the full grid incl. ghosts
    x, y = grid.space_centers()                      # 2D arrays (nx, ny)
    eta = y - cfg.y_wall
    sim.set_eta(eta)
    sim.set_eps(plus=cfg.eps_plasma, minus=cfg.eps_wall)
    phi0 = np.where(eta >= 0, cfg.phi_w * np.exp(-eta / cfg.shape_factor), cfg.phi_w)
    sim.set_phi(phi0)
    sim.set_f(0, electron_ic(grid, phi0, eta, cfg))   # helper functions in this example dir
    sim.set_f(1, ion_ic(grid, phi0, eta, cfg))

    # particle BCs (registration order = last writer wins)
    sim.add(bc.ZeroInflow("y_low"))
    sim.add(bc.AbsorbingWall())
    sim.add(bc.PrescribedInflow("y_high", species=0, f=electron_inflow(grid, cfg)))
    sim.add(bc.PrescribedInflow("y_high", species=1, f=ion_inflow(grid, cfg)))
    sim.add(bc.Periodic(axis=0))

    # potential BCs and wall charge
    sim.add(bc.Potential(x="periodic", y_low=("neumann", 0.0), y_high=("dirichlet", 0.0)))
    sigma = vls.SurfaceCharge(sigma0=cfg.phi_w / cfg.shape_factor)
    sim.add(sigma)
    sim.set_poisson_solver(vls.Poisson1stOrder(tol=1e-6, max_iter=100_000, omega=0.5))

    with HDF5Writer(path=cfg.out_dir, fields=["ne", "ni", "phi"], attrs=cfg,
                    prefix="output", digits=len(str(cfg.total_steps))) as writer:
        sim.add_diagnostic(writer, period=cfg.diag_steps, initial=True, final=True)

        def report(sim):
            print(f"step {sim.step_index} t={sim.time:.3f} sigma={sigma.value:.4e}")

        sim.add_diagnostic(report, period=cfg.diag_steps)
        sim.initialize()
        sim.run(cfg.total_steps, finalize_output=True)
```

```python
# examples/sheath_kinetic/plottings.py
from config import Config
cfg = Config()          # same parameters as the run, but also cross-check against h5 attrs
```

#### Output contract

Implement `vlasolver.io.HDF5Writer` as a callable in `python/vlasolver/io.py`. Users can
also call getters directly and save arrays with any package. The writer has no scheduling
logic and reads the fields prepared by the scheduler.

1. Load h5py when constructing the writer. If missing, suggest installing `vlasolver[io]`.
   Create the output directory and name files `{prefix}_{step_index:0{digits}d}.h5`,
   including the same zero padding at step zero as in `include/legacy.hpp`.
2. Resolve requested names through the getters, including `n<species>`, `f<species>`,
   `phi`, `Ex`, `Ey`, `eta` and named diagnostics. Transfer only requested fields. For
   distributions, copy one species at a time and release the buffer before requesting another.
3. Preserve file names and the legacy `VTKHDF/CellData/<name>` datasets. Write flat float64
   arrays including ghosts in C order, with axes `(x, y)` or `(x, y, vx, vy)` before flattening.
   Return C-contiguous copies from the bindings so `ravel(order="C")` can reuse the buffer.
4. Store config fields as file attributes for plotting and provenance. Test round trips.

Writes are asynchronous by default. Set `async_=False` for synchronous writes.
For asynchronous output, keep the writer context
open across initialization and all run segments. The callback copies requested arrays
on the simulation thread. One worker writes those copies while native `advance()`
releases the GIL. For multiple distributions, all but the last are written synchronously
to keep only one distribution copy in memory. Files appear under their final names
after close. An interrupted write may leave a `.h5.part` file.

The next callback waits for the previous write before copying more data. Use
`writer.flush()` before reading results inside the context. Context exit also waits
and propagates write errors. `finalize_output=True` schedules a final callback and
does not itself wait for disk I/O.

Check element order with a small asymmetric array. The regression checksums alone cannot
detect a permutation of the same values.

### 4.4 Mapping table: old CRTP hook -> new component

| Old (`ImmersedWorld` method) | New |
|---|---|
| `construct_surface()` | `sim.set_eta(numpy)` |
| `construct_permittivity()` | `sim.set_eps(plus=, minus=)` or arrays |
| `construct_normal_field()` | automatic in `initialize()` |
| `initialize_distribution()` | `sim.set_phi`, `sim.set_f` from numpy |
| `particle_boundary_conditions()` | list of `bc.*` hooks at `Stage.ParticleBC` |
| `potential_boundary_conditions()` | `bc.Potential(spec)` at `Stage.PotentialBC` |
| `poisson_jump_conditions()` | `SurfaceCharge` or `sim.set_jump(a, b)` |
| `compute_diagnostics()` + `extra_fields` | hook at `Stage.Diagnostics` publishing to `state.diagnostics` |
| `sheath_oml::load_oml_profile()` (CSV loader) | read the CSV in Python with numpy, pass arrays |
| `main()` INI parsing | `config.py` dataclass |

---

## 5. Extension tiers for users

| Tier | Mechanism | Compile? | When |
|---|---|---|---|
| 0 | Built-in components with config parameters | No | Common BCs |
| 1 | numpy arrays (`set_f`, `set_eta`, `PrescribedInflow(f=...)`) | No | Any IC/geometry/static profile |
| 1.5 | Python `Hook` subclass at a stage (host side, may call `get_*`/`set_*` on 2D fields) | No | Slow-changing scalars, logging, controllers. Never copy 4D `f` per step. |
| 2 | GPU expression strings | No | State-dependent per-cell BCs |
| 3 | C++ plugin `.so` compiled against installed headers, loaded at runtime | Yes, cached | Exotic kernels |
| 4 | Edit `include/` | Full rebuild | Developers |

### 5.1 Tier 2 sketch: expression evaluator

Same idea as `amrex::Parser` in WarpX: parse on the host into a small bytecode, run on device.

```cpp
// include/vlasolver/expr.hpp  (DRAFT, interface only)
enum class Op : int { PushConst, PushVar, Add, Sub, Mul, Div, Pow, Neg, Exp, Log, Sqrt, Abs,
                      Lt, Le, Gt, Ge, Select /* c ? a : b */ };
struct Instr { Op op; int arg; double value; };

class ExprProgram {
  public:
    // host: parse "exp(-(vx^2+vy^2)/(2*Te)) * (vy <= vc)" with named variables and constants
    static ExprProgram compile(const std::string& src,
                               const std::vector<std::string>& vars,
                               const std::map<std::string, double>& consts);
    // device: evaluate with a fixed-size stack
    KOKKOS_INLINE_FUNCTION double eval(const double* vars) const;
  private:
    Kokkos::View<Instr*> code_;   // copied to device once
    int max_stack_ = 0;
};

// Hook using it: variables x, y, vx, vy, t, phi, n0..n{N-1} at the cell
class ExpressionInflow : public Hook { /* side, species, ExprProgram */ };
```

Build tier 2 only after tiers 0 and 1 are working. It is self-contained and easy to unit test
(compare `eval` against Python `eval` on random inputs).

### 5.2 Tier 3 sketch: runtime C++ plugin

```cpp
// user's physics.cpp
#include <vlasolver/plugin.hpp>
class MyBC : public Hook { void apply(State& s) override; };
VLS_REGISTER_HOOK("my_bc", MyBC)     // expands to an extern "C" factory
```

```python
plugin = vls.load_plugin("physics.cpp")   # runs CMake against vlasolver-config.cmake, caches .so
sim.add(plugin.create("my_bc"), stage="particle_bc")
```

It must link against the *same* `libvlasolver` and Kokkos that the Python module uses, so
the installed CMake package config (Section 7) is a prerequisite.

---

## 6. Phased roadmap

Each phase ends in a working, testable state.

### Phase 0: Safety net (complete)
The nine toy cases in `tests/test_regression.py` compare HDF5 checksums against JSON
references in `tests/reference/`. Keep the existing OpenMP and CUDA baselines during migration.

### Phase 1: Core refactor in C++ (no Python yet)
1. Introduce `State`; move solver scratch into `Vlasolver`. Then make the species count and
   electron model runtime values (species table, non-template `Grid`).
2. Introduce `Hook`, `Stage` and `Simulation`; move the time loop out of `Vlasolver::solve()`.
3. Turn `PoissonSolver*` into `PoissonSolverBase` subclasses; remove the per-iteration
   `potential_boundary_conditions()` call.
4. Implement the built-ins: `ZeroInflow`, `Periodic`, `AbsorbingWall`, `PrescribedInflow`,
   `PotentialBC`, `SurfaceCharge`.
5. Port **one** example (`sheath_kinetic`) to a C++ `main.cpp` that uses only `Simulation`
   plus built-ins, with no subclassing. Pass the regression test.
6. Move the implementations into `src/*.cpp` and build `libvlasolver` as a compiled library.
   Move `Simulation::write()` out of the core. The legacy output helper calls
   `compute_diagnostics()` and then `Writer::write()`. Update the Phase 1.5 driver too.
   Gate HighFive and INIReader discovery and linkage behind an optional legacy examples
   target (disabled by default for Python installs). Keep the existing regression
   environment working through Phase 1.

### Phase 2: Native builds and CI
- `pyproject.toml`: switch the build backend to scikit-build-core.

  ```toml
  [build-system]
  requires = ["scikit-build-core>=0.10", "nanobind>=2.0"]
  build-backend = "scikit_build_core.build"

  [tool.scikit-build]
  wheel.packages = ["python/vlasolver"]
  cmake.build-type = "Release"
  # editable installs rebuild the C++ automatically on import:
  editable.rebuild = true
  # Set a persistent build directory per wheel tag, toolchain, backend and GPU target.
  ```

- `CMakeLists.txt` additions:

  ```cmake
  option(VLASOLVER_PYTHON "Build Python bindings" ON)
  file(GLOB_RECURSE VLASOLVER_SOURCES CONFIGURE_DEPENDS src/*.cpp)
  add_library(vlasolver_lib SHARED ${VLASOLVER_SOURCES})
  target_link_libraries(vlasolver_lib PUBLIC Kokkos::kokkos KokkosKernels::kokkoskernels)
  set_target_properties(vlasolver_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

  if(VLASOLVER_PYTHON)
    find_package(Python 3.14 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_core bindings/module.cpp)
    target_link_libraries(_core PRIVATE vlasolver_lib)
    install(TARGETS _core vlasolver_lib LIBRARY DESTINATION vlasolver)
  endif()
  ```

- Resolve both Kokkos packages before creating the library (Section 7). Require PIC for
  static dependencies linked into shared objects. Install the core alongside `_core` and
  check runtime library lookup from a clean environment outside the source tree.
- Verify native OpenMP and CUDA builds locally. Test the Python
  import with legacy examples disabled and no HighFive or HDF5 development packages.
- Run GitHub Actions directly on Ubuntu. Cache the OpenMP Kokkos and KokkosKernels install
  by OS, architecture, compiler version, dependency revisions and build flags. Exercise a
  cache miss and a hit. Build and import the Python module on every PR.
- During the port, install legacy-only dependencies separately for the C++ regression job.
  Keep running all nine cases, switching each driver to Python as it lands. Compare native
  OpenMP results to the references and CUDA to the documented GPU baseline (checklist 1.3).
- Retire the image workflow, container recipes and image-based launch instructions
  after native CI and local OpenMP and CUDA validation. Use uv for `dev.sh` and
  native CMake builds for `run.sh`. The site-specific HPC smoke test was waived
  for Phase 2.2.

### Phase 3: Bindings and first Python example
- Bind `Grid`, `Species`, `Simulation`, array setters and getters, built-in BCs, Poisson
  solvers and `compute_diagnostics()`.
- Handle NumPy C order vs. Kokkos layout in one place (`copy_in` / `copy_out`).
- Implement registration and batched advancement (Section 4.2). Test independent periods,
  coincident events, split runs, initial and final output and the no-diagnostics path.
- Test the optional `HDF5Writer` against Section 4.3 and a custom callback without h5py.
- Port `sheath_kinetic` to `main.py` + `config.py` and pass the regression test.

#### Reserved for multi-object support (decide now, implement later)

Multiple immersed objects (one signed distance `phi_k` per object, combined `eta = min_k phi_k`,
and `object_id = argmin_k phi_k` for per-object BCs, potentials, materials and surface charge)
is planned for **after** the frontend is finished. These five choices keep that later work
additive, so no user script breaks:

- [ ] **Reserve `object_id` in `State`.** Allocate `Kokkos::View<int**> object_id` (nx, ny), all
      zeros, meaning a single object 0. Built-in hooks may read it from day one.
- [ ] **Per-object hooks take keyword-only optional arguments.** For example,
      `bc.AbsorbingWall(*, species=None)` can later grow `object=None` without breaking callers.
      Avoid positional arguments on these constructors.
- [ ] **The potential spec's object entry can grow into a mapping.** Today:
      `bc.Potential(..., object=("dirichlet", phi_w))`. Later it also accepts
      `objects={0: ..., 1: ...}`, and the single-object form keeps working.
- [ ] **`SurfaceCharge` is one object's charge.** Its default target is object 0, and `.value`
      returns that object's sigma, so `SurfaceCharge(object=1)` fits later.
- [ ] **HDF5 output stays additive.** Write `eta` now; later add `object_id` and the per-object
      `phi_k` without renaming existing datasets.

Done later, with no frontend impact: ghost reconstruction using `phi_{object_id}` for closest
points and normals (avoids the kink in `min` between nearby objects); signed-distance
reinitialization inside `set_eta()` (scikit-fmm); setup-time resolution warnings (narrow gap,
thin body, curvature radius < dx); a `vlasolver.geometry` module (primitives, CSG, shapely
polygons); `sim.add_object(...)` next to `set_eta()`, which then means "single object 0".
The only non-additive future step is more than two material regions (objects nested inside
each other), which is a Poisson-solver change, not a frontend one.

### Phase 4: Port the remaining examples, delete C++ mains
- Order by difficulty: `cylinder`, `star` (1-species Boltzmann) -> `sheath`, `sheath_rough_wall`
  -> `sheath_oml` (CSV profile + registered Python diagnostics using NumPy).
- Move `advection` and `poisson` to `tests/cpp/`. Check convergence and error norms in
  memory, replacing the direct `Writer::write()` in `poisson`. Verify equivalent coverage
  before retiring their HDF5 checks. Run these tests alongside Python regressions in CI.
- Remove legacy drivers, INI files, adapter, C++ writer and legacy build option. Drop
  HighFive, native HDF5 and INIReader from CMake and CI.

### Phase 5: Distribution (Section 7)

Document the tested native installs and install the CMake package config.

### Later
- CPU wheels, Spack, Python hook subclasses, expression hooks and C++ plugins.
- AMR and multi-GPU on the stable API (Section 8).

---

## 7. Distribution plan

Use native source installs via uv or pip. Users need a C++20 compiler with OpenMP support
and, for GPU builds, a compatible CUDA toolkit and host compiler. Use Python 3.14 with
scikit-build-core and nanobind. Move h5py from base dependencies to an `io` extra.
Use `uv sync --extra io` or `pip install ".[io]"` for HDF5 examples and regression tests.
CI also tests a base install without h5py. The solver has no HDF5 link dependency.

Proposed build interfaces, to verify in Phase 2:

| Use case | Command from the checkout |
|---|---|
| CPU (OpenMP default) | `uv sync` or `pip install .` |
| CUDA (A100 example) | `CMAKE_ARGS="-DVLASOLVER_CUDA=ON -DKokkos_ARCH_AMPERE80=ON" uv sync` |
| Existing HPC installation | `CMAKE_PREFIX_PATH=/path/to/prefix CMAKE_ARGS="-DVLASOLVER_FETCH_KOKKOS=OFF" uv sync` |

- **Bundled by default.** Use CMake FetchContent with pinned, compatible Kokkos and
  KokkosKernels releases. Build both with PIC and consistent backend flags. Configure a
  compatible CUDA compiler before compiler detection. Reuse builds across editable installs,
  keeping build directories separate by toolchain, backend and GPU architecture.
- **External.** Load site modules first. Use `find_package` for both libraries, supporting
  `Kokkos_ROOT` and `KokkosKernels_ROOT` for separate prefixes. Use the site's matching
  compiler, backend and GPU architecture. Check runtime library discovery on a compute node
  with `srun python main.py`. This mode needs no Kokkos source downloads.

Install `vlasolverConfig.cmake` for downstream C++ consumers. Consider OpenMP wheels via
cibuildwheel and a Spack recipe later. Revisit GPU images only if a deployment need arises.

---

## 8. AMR and multi-GPU: do not block them

Not being implemented now. The requirement is only that nothing in the current design makes
them impossible later. Choices that keep the door open:

- **Python never holds raw View pointers long-term.** Getters return copies, so the internal
  data layout (patches, ranks) can change without breaking scripts.
- **Hooks and solvers take `State&`, never a user type,** and kernels capture only the Views
  they need. A later "for each patch" loop can wrap them.
- **No compile-time species count or electron model.** Nothing to re-instantiate per level or
  per rank.
- **Prefer physical quantities to cell counts in new code** (for example, integrate the wall
  flux times `dx` and divide by `Lx`, instead of dividing a cell sum by `nx_interior`). Both
  give the same result on a uniform grid; only the first survives refinement.

Known work that AMR or multi-GPU will need regardless of this design (for the record, not to
be designed now): coarse-fine flux correction (refluxing) and time subcycling for the PFC
scheme; a multilevel or distributed Poisson solver (the KokkosKernels GMRES used by the
2nd-order solver is single-device); halo exchange, which for the immersed-boundary
reconstruction must be at least 5 cells wide (`ghost_half_width`); global reductions; parallel
HDF5 output; boundary hooks that distinguish physical boundaries from patch or rank boundaries;
and coordinate-based inputs (`set_eta(func)`) alongside the index-based numpy arrays.
Parthenon (Kokkos-based block AMR) is worth evaluating before writing AMR from scratch.

---

## 9. Tools summary

| Purpose | Tool |
|---|---|
| Bindings | nanobind (>= 2.x, supports Python 3.14) |
| Build backend | scikit-build-core (works with `uv sync`, editable rebuilds) |
| C++ build | CMake >= 3.22, Kokkos and KokkosKernels as **shared/PIC** |
| Config | `dataclasses` (stdlib) |
| Diagnostics | Python callables, optional `HDF5Writer` via `vlasolver[io]` |
| Tests | pytest (regression), Catch2 or GoogleTest (C++ units) |
| CI | GitHub Actions: native OpenMP build and tests, cached Kokkos dependencies |
| HPC packaging | native source install with site modules, later Spack |
| Later | mpi4py (multi-GPU), cibuildwheel (CPU wheels) |

---

## 10. Gotchas checklist

- [ ] `Kokkos::finalize()` only after every Simulation/View owned by Python is destroyed
      (`session()` + `gc.collect()`; never rely on `atexit` ordering alone).
- [ ] No `KOKKOS_CLASS_LAMBDA` inside classes with virtual functions; copy to locals and use `KOKKOS_LAMBDA`.
      For classes that need device member functions (the Poisson solvers), keep the numerics in a
      non-polymorphic implementation class owned by the virtual wrapper.
- [ ] Kernels read species data from `state.species` (device); host code reads `state.species_h`.
      Only `set_species()` writes the table, so the two copies stay in sync.
- [ ] Release the GIL in `step()`/`advance()`; re-acquire it in the Python trampoline (`PyHook`).
- [ ] numpy is C order and Kokkos CUDA defaults to `LayoutLeft`; convert in one helper, and test it
      with a non-symmetric array.
- [ ] Arrays passed from Python include ghost cells; document the shape (`nx = nx_interior + 2*ngc`).
- [ ] BC ordering: list order means last writer wins, while old code used first-match `if/else`.
      Verify with the regression test.
- [ ] Hooks must not copy the 4D `f` to the host per step.
- [ ] Python 3.14 is required by `pyproject.toml`; verify availability on the cluster.
