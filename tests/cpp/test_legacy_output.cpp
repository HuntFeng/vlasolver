#include "legacy.hpp"
#include <Kokkos_Core.hpp>
#include <highfive/highfive.hpp>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    try {
        Simulation sim(Grid({4, 5, 4, 4}, 3, {0, 0}, {4, 5}), 1, ElectronModel::Kinetic);
        auto& state = sim.state();
        state.dt = 0.125;
        Kokkos::deep_copy(state.eta, 1.0);
        state.diagnostics["sample"] = Kokkos::View<double**>("sample", state.grid.ncells[0], state.grid.ncells[1]);
        std::vector<size_t> calls;
        sim.add_hook(Stage::Diagnostics, make_hook([&calls](State& s) {
            calls.push_back(s.step);
            Kokkos::deep_copy(s.diagnostics.at("sample"), 1.0 + s.time);
        }));

        // The last step falls between regular outputs. Each file must contain fresh data.
        const std::string folder = "test_legacy_output_data";
        legacy::run_with_output(sim, 3, 2, 3 * state.dt, folder, "diag", {"sample"});
        if (calls != std::vector<size_t>{0, 2, 3})
            throw std::runtime_error("expected one diagnostic call per output");
        for (size_t step : calls) {
            HighFive::File file(folder + "/diag_" + std::to_string(step) + ".h5", HighFive::File::ReadOnly);
            std::vector<double> values;
            file.getDataSet("VTKHDF/CellData/sample").read(values);
            if (values != std::vector<double>(state.eta.size(), 1.0 + step * state.dt))
                throw std::runtime_error("stale or incomplete diagnostic at step " + std::to_string(step));
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
