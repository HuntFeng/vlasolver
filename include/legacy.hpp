#pragma once
#include "hook.hpp"
#include "poisson.hpp"
#include "simulation.hpp"
#include "writer.hpp"
#include <Kokkos_Core.hpp>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <set>
#include <sstream>
#include <string>

/**
 * Legacy adapter: runs a CRTP World example through Simulation with the old output schedule and
 * file names. Temporary; removed once every example is ported (Phase 4).
 */
namespace legacy {

/** Delete `folder` if it exists and recreate it empty (what the old Writer constructor did). */
inline void prepare_folder(const std::string& folder) {
    if (std::filesystem::exists(folder))
        std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
}

/** "<folder>/<prefix>_<step>.h5", with `step` zero-padded to the digit count of `total_steps`. */
inline std::string output_path(const std::string& folder, const std::string& prefix, size_t step, size_t total_steps) {
    std::ostringstream oss;
    oss << std::setw(std::to_string(total_steps).length()) << std::setfill('0') << step;
    return folder + "/" + prefix + "_" + oss.str() + ".h5";
}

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
    prepare_folder(folder);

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

    auto write = [&](double time) {
        Kokkos::printf("(Writer) Writing step %zu at time %f\n", world.step, time);
        sim.write(output_path(folder, prefix, world.step, world.total_steps), fields);
    };

    Kokkos::printf("Step %zu:\n", world.step);
    sim.initialize();
    write(0.0);

    for (size_t k = 1; k <= world.total_steps; ++k) {
        Kokkos::printf("Step %zu:\n", k);
        sim.step();
        if (world.step % world.diag_steps == 0)
            write(world.step * world.dt);
    }
    if (world.step % world.diag_steps != 0)
        write(world.total_time);
}

} // namespace legacy
