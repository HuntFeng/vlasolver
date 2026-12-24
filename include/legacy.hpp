#pragma once
#include "hook.hpp"
#include "poisson.hpp"
#include "simulation.hpp"
#include <cstddef>
#include <memory>
#include <set>
#include <string>
#include <utility>

/**
 * Legacy adapter: runs a CRTP World example through Simulation with the old output schedule and
 * file names. Temporary; removed once every example is ported (Phase 4).
 */
namespace legacy {

/** Delete `folder` if it exists and recreate it empty (what the old Writer constructor did). */
void prepare_folder(const std::string& folder);

/** "<folder>/<prefix>_<step>.h5", with `step` zero-padded to the digit count of `total_steps`. */
std::string output_path(const std::string& folder, const std::string& prefix, size_t step, size_t total_steps);

/** Initialize the configured simulation and write diagnostics at step zero, each interval and the final step. */
void run_with_output(Simulation& sim, size_t total_steps, size_t diag_steps, double total_time,
                     const std::string& folder, const std::string& prefix, const std::set<std::string>& fields);

/**
 * Run `world` (a class derived from World<W>) for world.total_steps steps of world.dt, the way the
 * old Vlasolver::solve() did:
 *  - World methods become hooks: initialize_distribution() at Setup, particle_boundary_conditions()
 *    at ParticleBC, compute_diagnostics() at Diagnostics and, if `poisson` is set,
 *    potential_boundary_conditions() at PotentialBC and poisson_jump_conditions() at
 *    JumpConditions (each once per field solve).
 *  - Output at step 0, every world.diag_steps steps, and at the last step if it is not on that
 *    schedule. `fields` are written to output_path(folder, prefix, step, world.total_steps).
 * `poisson` may be null (no field solve, e.g. pure advection).
 */
template <typename W>
void run(W& world, std::shared_ptr<PoissonSolverBase> poisson, const std::string& folder, const std::string& prefix,
         const std::set<std::string>& fields) {
    Simulation sim(world);
    sim.add_hook(Stage::Setup, make_hook([&world](State&) { world.initialize_distribution(); },
                                         "legacy_initialize_distribution"));
    sim.add_hook(Stage::ParticleBC, make_hook([&world](State&) { world.particle_boundary_conditions(); },
                                              "legacy_particle_boundary_conditions"));
    sim.add_hook(Stage::Diagnostics,
                 make_hook([&world](State&) { world.compute_diagnostics(); }, "legacy_compute_diagnostics"));
    if (poisson) {
        sim.add_hook(Stage::PotentialBC, make_hook([&world](State&) { world.potential_boundary_conditions(); },
                                                   "legacy_potential_boundary_conditions"));
        sim.add_hook(Stage::JumpConditions, make_hook([&world](State&) { world.poisson_jump_conditions(); },
                                                      "legacy_poisson_jump_conditions"));
        sim.set_poisson_solver(std::move(poisson));
    }

    run_with_output(sim, world.total_steps, world.diag_steps, world.total_time, folder, prefix, fields);
}

} // namespace legacy
