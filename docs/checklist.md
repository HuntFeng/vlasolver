# Vlasolver Python Front End: Progress Checklist

Companion to `python_frontend_plan.md`. Each sub-phase should end with the regression test
passing. If one doesn't, stop and fix it before moving on.

Design decisions (see the plan's status section): the species count and electron model are
runtime values (species table, no `<N, EM>` templates); all species share one spatial grid;
AMR and multi-GPU are deferred, as long as the design does not block them.

The target is a native uv/pip install with registered Python diagnostics and optional HDF5 I/O. Completed entries below
record the original container and C++ writer setup. Phase 2 retired the image workflow and recipes after
native validation. Phase 4 retired the C++ writer after verifying the replacement drivers.

## Phase 0: Safety net and CI

**0.1 Make CPU builds work**
- [x] Remove `#include <Cuda/Kokkos_Cuda_Team.hpp>` from `include/poisson_1st_order.hpp`
- [x] Build every example with the Kokkos OpenMP (or Serial) backend locally
- [x] Confirm the OpenMP results match the CUDA results within a loose tolerance.
      Originally 6/8 agreed to 1e-8. Differences were ~4e-6 for `sheath_rough_wall` and
      ~3e-3 for `cylinder`, with ~1e-11 run-to-run variation on CUDA for `cylinder`.
      See 1.7 for the investigation of the two backend differences.

**0.2 Toy-size configs**
- [x] Add an `input_ci.ini` to each example (e.g. `nx=8, ny=32, nvx=nvy=16`, 20 steps)
- [x] Check that each toy run finishes in under ~10 s on CPU (`star`, `sheath_oml`: 4 steps, ~10 s;
      the 2nd-order solver rebuilds its ILU on every solve even though the matrix is fixed)

**0.3 Checksums**
- [x] Write `tests/checksum.py`: read the HDF5 output and dump sum, sum of absolute values, min and max per field to JSON
- [x] Generate reference JSONs from the current `main` and commit them under `tests/reference/`
- [x] Write `tests/test_regression.py` (pytest): run each toy example and compare against its reference with `rtol` ~1e-8
- [x] Add `--update-references` to regenerate the references when a change is meant to alter results

**0.4 Unit tests (start small)**
- [~] Add Catch2 to CMake: deferred. Revisit in Phase 1 (built-in hooks) or Phase 3, where pytest
      through the bindings may cover the same ground
- [x] Test the Poisson stencils: `poisson` (16x16) and `poisson_32` (32x32) checksum cases in
      `tests/test_regression.py`, with the current `examples/poisson` output as the reference
- [x] Ghost reconstruction: covered by the `advection` regression case

**0.5 GitHub Actions**
- [x] Build an OpenMP container with Kokkos and KokkosKernels, and push it to GHCR (or use `actions/cache` on the Kokkos install)
      (superseded by native Ubuntu CI in Phase 2.2)
- [x] Workflow `ci.yml`: build, unit tests, toy regression on every PR (no C++ unit tests, see 0.4)
- [~] Compile-only CUDA job in an `nvidia/cuda` container: dropped. CUDA is built and run locally;
      before merging Phase 1 refactors, build `build-cuda` and run one example on the GPU (nvcc rejects
      kernel lambdas in private/protected member functions and host-only calls in kernels, which
      the OpenMP build accepts)
- [~] Make CI a required check on `main`, do this later

**0.6 Full-size validation (off GitHub)** Dropped
- [~] `scripts/validate_hpc.sh`: full-size `sheath_kinetic` and `sheath`, plus the `advection` and `poisson` convergence studies
- [~] Automatic checks: wall potential against the analytic `phi_w`, measured convergence order
- [~] Decide how it runs: by hand before releases, or as a cron job on the cluster

## Phase 1: C++ core refactor (no Python yet)

**1.1 State**
- [x] Add `State<N, EM>` holding the physics fields, species and time (`include/state.hpp`)
- [x] Make `World` hold a `State` and forward to it (incremental step): `World` inherits from
      `State`, so the CRTP examples still see `f`, `eta`, ... unqualified. `current_step` became
      `step` and `extra_fields` became `diagnostics`
- [x] Move `flux`, `flux_1st`, `df` into `Vlasolver`
- [x] Regression passes (OpenMP; CUDA build compiles and `sheath_kinetic` matches on the GPU)

**1.1b Runtime species and electron model**
- [x] `SpeciesParams` (m, q, T, velocity grid) and the species table in `State`
      (`species` device View + `species_h` host mirror, written only by `set_species()`)
      (`include/species.hpp`; also stores `Lvx`, `Lvy` so the CFL warning keeps the old `vmax`)
- [x] `State` takes `nspecies` and `ElectronModel` at runtime; drop the `<N, EM>` template
- [x] `Grid` without a template: spatial origin/size shared by all species, plus `nvx`, `nvy`
      (`center(i, j, iv, jv, p)` and `spacing(p)` overloads take a `SpeciesParams`, same arithmetic
      as the old per-species `center`/`spacing`)
- [x] Port the kernels in `vlasov.hpp`, both Poisson solvers and `Writer` (runtime species
      loop, captured `boltzmann` flag). `pfc_update` copies `species_h(sp)` on the host and
      captures it by value; kernels that loop over species read the device table
- [x] Legacy examples: `World<WT>` passes species count and model to `State`; `main()` calls
      `set_species()`; kernel uses of `m[sp]`, `q[sp]`, `grid.center(..., sp)` read the table.
      The kinetic examples abort if the electron and ion spatial grids in the ini differ
- [x] Regression passes (OpenMP, all 9 cases at rtol 1e-8)
- [x] Timing: no measurable slowdown vs. 1.1 on the toy configs and one larger run (CPU and GPU)
      (toy configs, min of 3 runs: CPU ratios 0.75-1.08, GPU 0.98-1.09 apart from the 0.1 s
      `advection` run; full-grid `sheath_kinetic`, 10 steps on GPU: 19.32 s -> 19.35 s.
      The full-grid run was not timed on CPU)
- [x] CUDA build compiles and one example matches on the GPU (7/9 match, same as the 1.1
      baseline CUDA build: `cylinder` and `sheath_rough_wall` differ as documented in 0.1)

**1.2 Hooks and Simulation**
- [x] Add the `Stage` enum and `Hook` base class (`include/hook.hpp`; plus `FunctionHook` /
      `make_hook()` wrapping a host callable)
- [x] Add `Simulation` with `initialize()`, `step()`, `advance()`, `write()`
      (`step` is incremented at the start of `step()`, so hooks inside step k see `step == k`)
      (`include/simulation.hpp`. Owns its `State`, or borrows one, e.g. a legacy `World`. The field
      solve is a temporary `std::function` slot, `set_field_solver()`, until 1.3. `time` now
      advances by `dt` per step; nothing read it before)
- [x] Move the time loop out of `Vlasolver::solve()`; `Vlasolver` becomes a numerics engine on `State`
      (non-template, holds `State&`; public `space_update`, `velocity_update`, `extrapolate_ib`,
      `compute_charge_density`, `build_ghost_reconstruction`. The constructor no longer builds the
      ghost tables: `Simulation::initialize()` does, after `eta` is final)
- [x] `Writer` is a non-template `Writer::write(state, path, fields)`: no folder handling, file
      naming or diagnostics (those moved to `Simulation::write()` and the legacy adapter)
- [x] Legacy adapter: run the CRTP examples through `Simulation` (`World` methods as hooks,
      old output schedule and file names) (`include/legacy.hpp`: `legacy::run(world, poisson, folder,
      prefix, fields)`. `initialize_distribution`, `particle_boundary_conditions` and
      `compute_diagnostics` become hooks; the Poisson solvers still call `potential_boundary_conditions`
      and `poisson_jump_conditions` themselves until 1.3. The per-substage "(VlasovSolver) ..." log
      lines are gone; "Step k:" and "(Writer) ..." remain)
- [x] Regression passes (OpenMP, all 9 cases at rtol 1e-8; CUDA build compiles and 7/9 match on the
      GPU, same as the 1.1 baseline: `cylinder` and `sheath_rough_wall` differ as documented in 0.1)

**1.3 Poisson solvers**
- [x] Add `PoissonSolverBase` with a virtual `solve()` and `compute_electric_field()`
      (`include/poisson.hpp`; plus `setup(State&)`, called by `Simulation::initialize()` after the
      normals and ghost tables. Solvers take `State&` per call, never call back into user code.
      `Simulation::set_poisson_solver(shared_ptr)` replaces the temporary `set_field_solver()`;
      the CRTP `PoissonSolver<T>` and advection's `EmptyPoissonSolver` are gone (no solver = no solve))
- [x] Port the 1st- and 2nd-order solvers to it (numerics stay in a non-polymorphic
      implementation class, since `KOKKOS_CLASS_LAMBDA` must not copy a vtable to the GPU)
      (`Poisson1stOrderImpl` / `Poisson2ndOrderImpl` on `State&`, built in `setup()`. The wrappers
      take only parameters, e.g. `std::make_shared<PoissonSolver1stOrder>(1e-6, 1e5, 0.5)`.
      `omega` stays a `float` so the default is still 1.9f; the double 1.9 shifts `cylinder`)
- [x] Remove the per-iteration `potential_boundary_conditions()` call
      (the legacy adapter registers `potential_boundary_conditions()` at `PotentialBC` and
      `poisson_jump_conditions()` at `JumpConditions`, once per solve. Note the 1st-order solver
      used to call jump conditions *before* the BCs; `sheath_kinetic` now accumulates `sigma_w` at
      the end of `poisson_jump_conditions()` to keep that order. `sheath_oml`'s guard also removed)
- [x] Regression passes (the `sheath_kinetic` `last_step` guard is no longer needed)
      (OpenMP, 8/9 bit-identical at rtol 1e-8. `sheath` changed on purpose and its reference was
      regenerated: its floating wall relaxed `E_w` toward flux balance inside every Gauss-Seidel
      iteration, which went unstable once called once per step. It is now Dirichlet `phi_w` on
      the bottom ghost rows. The old loop pinned `phi_w` on the first interior row, so the sheath
      moves by about one cell (dy = 0.625 toy, 0.16 production); interior `ni` changes by ~2e-5
      and `ne` by ~1e-2. A face-centred wall at y = 0 is a candidate for `PotentialBC` in 1.4)
- [x] CUDA build compiles and one example matches on the GPU (7/9 match, same as the 1.1
      baseline: `cylinder` and `sheath_rough_wall` differ as documented in 0.1)

**1.4 Built-in hooks (only what `sheath_kinetic` needs)**
- [x] `ZeroInflow` (particle hooks in `include/bc/particle.hpp`, namespace `bc`)
- [x] `Periodic`
- [x] `AbsorbingWall`
- [x] `PrescribedInflow` (one full ghost slab per species with an adjustable scalar multiplier)
- [x] `PotentialBC` (`include/bc/potential.hpp`, first match wins in order x low, x high,
      y low, y high, object, interior)
- [x] `SurfaceCharge` (`include/physics/surface_charge.hpp`, horizontal wall with plasma
      above it. Register the charge at `StepEnd` to integrate flux with `dx` and divide by
      `Lx`. Register `charge->jump_conditions()` at `JumpConditions` to publish `jump_b = -sigma`.)
- [x] Hook tests pass on OpenMP and CUDA (`tests/cpp/test_hooks.cpp`, run by CTest).
      All 9 OpenMP regression cases and the CUDA `sheath_kinetic` case pass at rtol 1e-8.

**1.5 First port**
- [x] Rewrite `sheath_kinetic/main.cpp` using `Simulation` and the built-ins, with no subclassing.
      `bc::ElectronInflowScale` applies the ghost potential and per-column ion/electron density
      ratio after `PrescribedInflow`. At `JumpConditions`, publish the wall charge before
      accumulating flux for the next solve. This preserves the initial and half-step samples.
- [x] Hook tests pass on OpenMP and CUDA. All 9 OpenMP regressions and the CUDA
      `sheath_kinetic` regression pass at rtol 1e-8 with unchanged references.

**1.6 Compiled library**
- [x] Move the implementations out of the headers into `src/*.cpp` (headers keep declarations
      and the small `KOKKOS_INLINE_FUNCTION` helpers)
- [x] Build `libvlasolver` as a shared library and link the examples against it.
      Kokkos and KokkosKernels both need position-independent code.
- [x] Replace core `Simulation::write()` with `compute_diagnostics()`. The legacy adapter
      and the Phase 1.5 port share `legacy::run_with_output()`, which runs diagnostics before
      calling `Writer::write()` at each output step.
- [x] Limit HighFive, native HDF5 and INIReader to optional legacy targets. CI builds
      and tests the core with `VLASOLVER_BUILD_LEGACY_EXAMPLES=OFF`, then enables the
      examples for the HDF5 output test and regression suite. The default is ON.
- [x] Both C++ tests pass on OpenMP and CUDA. All 9 OpenMP and 7/9 CUDA regressions
      match the unchanged references at rtol 1e-8. For `cylinder` and `sheath_rough_wall`,
      all saved fields matched the Phase 1.5 CUDA build exactly in a direct comparison.
      The existing CUDA image needed a local PIC rebuild of Kokkos and KokkosKernels.

**1.7 OpenMP and CUDA numerical consistency**

- [x] Order the writes in `Poisson1stOrderImpl::apply_boundary_conditions()`.
      Restore Dirichlet values first, then fill the y faces, then the x faces and
      corners. Neumann and periodic copies always see completed sources. Symmetric
      ghosts reflect across each domain edge they lie beyond.
- [x] Add `tests/cpp/test_numerics.cpp` to CTest. It checks all ghost layers and
      corners where a fixed-potential object meets a zero-Neumann wall, plus
      symmetric, mixed periodic/Neumann and doubly periodic cases. On the cylinder
      grid, `phi(11,0)` now equals `phi(11,4)` at the wall potential of -66.666667
      on both backends. The old OpenMP ghost was -66.607277 at step 0.
- [x] Stabilize `Vlasolver::closest_point()`. If projection has not converged after 100 iterations,
      bisect local sign-changing edges and refine the nearest crossing with damped
      tangential steps. Reject spurious cubic zeros in regions with same-sign samples.
      The test checks circle distances, the rough-wall distance that previously varied
      from 2.553 to 3.862 (now 3.6746185087), and reconstruction weights after a
      1.78e-15 perturbation to `eta`.
- [x] Validate the saved fields before regenerating OpenMP references. At steps 0,
      10 and 20 the largest absolute OpenMP/CUDA differences including ghosts were
      5.91e-12 for `cylinder` and 3.20e-14 for `sheath_rough_wall`. Repeated CUDA
      `cylinder` fields matched exactly. One and four OpenMP threads produced
      identical fields for both cases. The distance fix also changed `advection`
      and `sheath_oml`. Across the two circular toy geometries, all 8,334 quadrature
      distances matched the analytic values within 1.4e-15. Updated only these four
      references.
- [x] Update `tests/test_regression.py`. All three CTest tests and all nine toy
      regressions pass on both OpenMP and CUDA at the existing checksum `rtol=1e-8`.

## Phase 2: Native builds and CI

**2.1 Python build**
- [x] Switch to scikit-build-core and nanobind. Python installs enable `VLASOLVER_PYTHON`
      and disable legacy examples and C++ tests by default. `_core.backend` queries the
      linked solver without initializing Kokkos.
- [x] Default Python builds to OpenMP. `VLASOLVER_FETCH_KOKKOS=ON` builds pinned PIC
      Kokkos and KokkosKernels 4.7.04. Tested `OFF` with separate 4.5.01 package prefixes.
- [x] Support `VLASOLVER_CUDA`, compiler selection and explicit GPU architecture.
      Built and imported with CUDA 13.4, `nvcc_wrapper` and `Kokkos_ARCH_AMPERE80`.
      GPU execution remains in 2.2.
- [x] Separate editable build directories by wheel tag, build type, toolchain, backend
      and GPU target. Verified incremental rebuild on import and a warm reinstall with
      no recompilation.
- [x] Verified `uv sync` and imported `vlasolver._core` outside the checkout without
      HighFive or HDF5 development packages. The installed extension resolves its
      adjacent `libvlasolver.so` via `$ORIGIN` with `LD_LIBRARY_PATH` unset.
- [x] Move h5py to the `io` extra. CI checks the base import without h5py before
      enabling `--extra io`. All three CTest tests and nine OpenMP regressions pass
      with the unchanged Phase 1.7 references.

**2.2 Native validation and container retirement**
- [x] Configure native Ubuntu 24.04 CI. Cache the OpenMP dependency install by OS,
      architecture, compiler version, dependency revisions and build flags. Locally
      built Kokkos and KokkosKernels 4.7.04 from pinned archives, restored the
      archived prefix and passed both standalone CTest tests in a fresh build.
- [x] Add CI steps to build and import the Python module outside the checkout before
      installing legacy dependencies. Verified locally without h5py, then installed
      HighFive 2.10.1, Ubuntu HDF5 and INIReader and enabled the io extra. Missing
      regression executables fail on GitHub Actions.
- [x] Verified a [cache miss](https://github.com/HuntFeng/vlasolver/actions/runs/52029531011)
      and [cache hit](https://github.com/HuntFeng/vlasolver/actions/runs/52029932003)
      on GitHub Actions at `086717c`. Both passed the Python import, CTest and all nine regressions.
- [x] Native OpenMP and CUDA each passed all three CTest tests and all nine cases
      against the unchanged Phase 1.7 references at `rtol=1e-8` on Ubuntu 24.04.
- [x] Verified the local external OpenMP install with a Python import and all nine
      native cases. The CUDA regression executables targeted AMPERE80 and ran on
      an NVIDIA RTX A1000 Laptop GPU. The local AMPERE86 Python build imported
      outside the checkout with LD_LIBRARY_PATH unset and reported `Cuda`.
- [~] Skipped the site module and compute node smoke test. Local validation and
      hosted CI were accepted for retirement. Cluster-specific setup remains unverified.
- [x] Retired the image publication workflow and container recipes. Replaced the
      development shell with uv and the Slurm launcher with native CMake commands.
      Documented native builds, execution, debugging and profiling in the README.
      Locally verified all nine OpenMP cases through `dev.sh` and the four-step
      Star case through `run.sh`.

## Phase 3: Bindings and the first Python example

**3.1 Bindings**
- [x] `initialize`, `finalize`, plus a `session()` context manager
- [x] `Grid` (shared spatial grid) and `Species` (m, q, T, velocity grid)
- [x] `Simulation` (one class, any species count) and the Python `Simulation` wrapper
- [x] `copy_in` / `copy_out` helpers, tested with a non-symmetric array (layout check)
- [x] Setters: `set_eta`, `set_eps`, `set_phi`, `set_f`
- [x] Getters: `get_phi`, `get_n`, etc. (returning copies)
- [x] Built-in hooks and Poisson solvers
- [x] Bind `compute_diagnostics()` and getters for named diagnostics and per-species fields
- [x] Expose read-only `step_index` and `time`. Release the GIL in C++ `step()` and `advance()`

**3.2 Registered Python diagnostics (plan Section 4.2)**
- [x] Add `sim.add_diagnostic(callback, *, period, initial=False, final=False)`. Accept
      functions and callable objects, reject invalid periods and preserve registration order
- [x] Dispatch initial callbacks after initialization. Implement `run(nsteps, finalize_output=False)`
      using C++ `advance()` between due steps. Route Python `step()` and `advance()` through it
- [x] Compute derived fields once per due step, then invoke callbacks with the GIL held
- [x] Test periods 4 and 6 across split runs, shared step 12, aligned and off-period final
      output, zero steps and one native advance with no callbacks
- [x] Run a custom NumPy diagnostic without h5py or a Python `Hook` subclass

**3.3 Optional HDF5 output (plan Section 4.3)**
- [x] Implement callable `vlasolver.io.HDF5Writer`. Load h5py on construction and explain
      how to install `vlasolver[io]` if missing
- [x] Copy only requested fields and process one distribution species at a time
- [x] Test zero-padded file names, `VTKHDF/CellData/<name>`, flat float64 arrays with ghosts,
      C order on asymmetric data and config attribute round trips
- [x] Default to asynchronous writes with one pending snapshot. Test overlap with native
      stepping, snapshot isolation and write failures on context exit

**3.4 Reserve room for multiple objects (no implementation yet)**
- [x] `object_id` view in `State`, all zeros
- [x] Keyword-only arguments on the per-object hooks
- [x] `SurfaceCharge` targets object 0 by default

**3.5 First Python example**
- [x] `examples/sheath_kinetic/config.py` (dataclass)
- [x] Register the writer and progress logger in `examples/sheath_kinetic/main.py`
- [x] `plottings.py` reads the config and cross-checks the HDF5 attributes
- [x] Regression test runs the Python version and passes

## Phase 4: Port the remaining examples

- [x] `cylinder`
- [x] `star`
- [x] `sheath`
- [x] `sheath_rough_wall`
- [x] `sheath_oml` (CSV read with NumPy and registered Python diagnostics)
- [x] Move `advection` and `poisson` to `tests/cpp/`. Check error norms and convergence
      in memory, replacing direct writer calls. Verify coverage before retiring HDF5 checks
- [x] Run Python example regressions and C++ convergence tests together in native CI
- [x] Remove legacy example mains, INI files, adapter, C++ writer and legacy build option
- [x] Remove HighFive, native HDF5 and INIReader dependencies from CMake and CI

OpenMP verification covered the six unchanged Python checksum references at
`rtol=1e-8`. CTest retains the former whole-field checksums for advection at
steps 0 and 32 and Poisson at both resolutions, including ghosts. It also checks
maximum errors near the wall and in free space for advection (16, 32, 64)
and in the potential and gradient for Poisson (16, 32).

## Phase 5: Distribution (first pass)

- [x] Test and document uv and pip source installs for OpenMP, CUDA and external Kokkos
      packages, including compiler requirements and separate package prefixes
- [x] Install `vlasolverConfig.cmake`
- [x] README with a minimal callback example, optional `[io]` install and native Slurm commands
- [x] Verify `srun python main.py` on a local single-node Slurm 23.11.4 cluster.
      The callback passed and all six example checksum regressions passed through
      `srun --ntasks=1 --gres=gpu:1` on CUDA at `rtol=1e-8`.

Tested uv and pip source builds with Python 3.14.5, GCC 13.3 and Kokkos
4.7.04. Bundled OpenMP and CUDA builds reused local dependency sources
and preinstalled build tools. External OpenMP used separate `Kokkos_ROOT`
and `KokkosKernels_ROOT` prefixes. The standalone CMake consumer built and
ran with bundled and external packages. All four OpenMP CTests passed.
All 24 Python tests passed at `rtol=1e-8` on OpenMP and on an RTX A1000
Laptop GPU with CUDA 13.4 and `Kokkos_ARCH_AMPERE86`. The README callback
reported steps 0, 2, 4 and 5 on both backends.

## Phase 6: Polish
The goal is to make user experience easy and intuitive. Installation process, running (developing their own) examples must be simple and intuitive.
- [x] Make vlasolver.io part of the installation instead of extra package user needs to install
- [x] remove unnecessary python packages like the dev group under [dependency-group]
- [x] pandas, scipy, sympy and tqdm are only specific to some examples and they are not part of this vlasolver project, so remove them from pyproject.toml. If possible, put them into those example which needed them. Better to put those requirements into the specific example folder. I'm not sure, I'll leave the decision to you.
- [x] remove cache-keys in pyproject.toml and ask users to rebuild things using the --reinstall-package flag in uv.
- [x] Simplify README.md, use bullet points, make sentences short and concise. Make the README.md user-oriented. By user I mean people who will install and use this project as library.

## Later (not part of this effort)

- [ ] Python `Hook` subclasses (trampoline)
- [ ] Expression strings (tier 2)
- [ ] C++ plugins (tier 3)
- [ ] Spack package and CPU wheels
- [ ] Multiple objects
- [ ] AMR and multi-GPU (deferred; keep the design from blocking them, plan Section 8)
