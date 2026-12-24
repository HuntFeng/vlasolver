#include "legacy.hpp"
#include "writer.hpp"
#include <Kokkos_Core.hpp>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace legacy {

void prepare_folder(const std::string& folder) {
    if (std::filesystem::exists(folder))
        std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
}

std::string output_path(const std::string& folder, const std::string& prefix, size_t step, size_t total_steps) {
    std::ostringstream oss;
    oss << std::setw(std::to_string(total_steps).length()) << std::setfill('0') << step;
    return folder + "/" + prefix + "_" + oss.str() + ".h5";
}

void run_with_output(Simulation& sim, size_t total_steps, size_t diag_steps, double total_time,
                     const std::string& folder, const std::string& prefix, const std::set<std::string>& fields) {
    prepare_folder(folder);
    const auto& state = sim.state();
    auto write = [&](double time) {
        Kokkos::printf("(Writer) Writing step %zu at time %f\n", state.step, time);
        sim.compute_diagnostics();
        Writer::write(state, output_path(folder, prefix, state.step, total_steps), fields);
    };

    Kokkos::printf("Step %zu:\n", state.step);
    sim.initialize();
    write(0.0);

    for (size_t k = 1; k <= total_steps; ++k) {
        Kokkos::printf("Step %zu:\n", k);
        sim.step();
        if (state.step % diag_steps == 0)
            write(state.step * state.dt);
    }
    if (state.step % diag_steps != 0)
        write(total_time);
}

} // namespace legacy
