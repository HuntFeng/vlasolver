#include "bc/particle.hpp"
#include "bc/potential.hpp"
#include "legacy.hpp"
#include "physics/surface_charge.hpp"
#include "poisson_1st_order.hpp"
#include "simulation.hpp"
#include <INIReader.h>
#include <Kokkos_Core.hpp>
#include <iostream>
#include <memory>
#include <string>

namespace {
// Deuterium plasma in electron units.
constexpr double me = 1.0, mi = 2 * 1836.0;
constexpr double Te = 1.0, Ti = 0.1;
constexpr double y_wall = 2.5, shape_factor = 2.5;
constexpr int electron = 0, ion = 1;

void initialize_plasma(Simulation& sim, double phi_w) {
    using Kokkos::exp;
    using Kokkos::pow;
    using Kokkos::sqrt;
    using Kokkos::numbers::pi;
    auto& s = sim.state();
    const auto grid = s.grid;
    auto [nx, ny, nvx, nvy] = grid.ncells;
    const int g = grid.ngc;
    auto eta = s.eta;
    auto phi = s.phi;
    Kokkos::deep_copy(s.eps_p, 1.0);
    Kokkos::deep_copy(s.eps_m, 4.0);
    Kokkos::parallel_for(
        "Initial potential", Kokkos::MDRangePolicy({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(int i, int j) {
            eta(i, j) = grid.center(i, j)[1] - y_wall;
            phi(i, j) = eta(i, j) >= 0.0 ? phi_w * exp(-eta(i, j) / shape_factor) : phi_w;
        });

    // The top reservoir uses the same distributions evaluated at zero potential.
    // ElectronInflowScale supplies the local potential and density correction there.
    Kokkos::View<double****> fe_top("fe_top", nx, g, nvx, nvy);
    Kokkos::View<double****> fi_top("fi_top", nx, g, nvx, nvy);
    const int top = ny - g;
    const double v_th_e = sqrt(Te / me), v_th_i = sqrt(Ti / mi);
    const double u0 = sqrt(Te / mi); // Bohm velocity
    auto species = s.species;
    auto f = s.f;
    Kokkos::parallel_for(
        "Initial distributions and inflow", Kokkos::MDRangePolicy({0, 0, g, g}, {nx, ny, nvx - g, nvy - g}),
        KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
            if (eta(i, j) < 0.0)
                return;
            const double potential = j >= top ? 0.0 : phi(i, j);
            const double vxe = species(electron).vx(iv, g), vye = species(electron).vy(jv, g);
            const double v_ce = sqrt(2 * (potential - phi_w) / me);
            const double fe = vye <= v_ce
                                  ? exp(-(pow(vxe, 2) + pow(vye, 2)) / (2.0 * pow(v_th_e, 2)) + potential) /
                                        (2.0 * pi * pow(v_th_e, 2))
                                  : 0.0;

            const double vxi = species(ion).vx(iv, g), vyi = species(ion).vy(jv, g);
            const double v_ci = -sqrt(2 * Kokkos::abs(potential) / mi);
            const double fi = vyi <= v_ci
                                  ? exp(-(pow(vxi, 2) + pow(sqrt(pow(vyi, 2) - pow(v_ci, 2)) - u0, 2)) /
                                        (2.0 * pow(v_th_i, 2))) /
                                        (2.0 * pi * pow(v_th_i, 2))
                                  : 0.0;
            if (j >= top) {
                fe_top(i, j - top, iv, jv) = fe;
                fi_top(i, j - top, iv, jv) = fi;
            } else {
                f(i, j, iv, jv, electron) = fe;
                f(i, j, iv, jv, ion) = fi;
            }
        });

    using bc::Side;
    sim.add_hook(Stage::ParticleBC, std::make_shared<bc::ZeroInflow>(Side::YLow));
    sim.add_hook(Stage::ParticleBC, std::make_shared<bc::AbsorbingWall>());
    sim.add_hook(Stage::ParticleBC, std::make_shared<bc::PrescribedInflow>(Side::YHigh, electron, fe_top));
    sim.add_hook(Stage::ParticleBC, std::make_shared<bc::ElectronInflowScale>(Side::YHigh, electron, ion));
    sim.add_hook(Stage::ParticleBC, std::make_shared<bc::PrescribedInflow>(Side::YHigh, ion, fi_top));
    sim.add_hook(Stage::ParticleBC, std::make_shared<bc::Periodic>(0)); // wrap corners last
}
} // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard guard(argc, argv);

    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <input_file_path>\n";
        return 1;
    }
    std::string input_file_path = argv[1];
    INIReader reader(input_file_path);
    if (reader.ParseError() < 0) {
        std::cout << "Can't load input file, please specify path\n";
        return 1;
    }
    double x_min_e            = reader.GetReal("grid_electron", "x_min", 0.0);
    double y_min_e            = reader.GetReal("grid_electron", "y_min", 0.0);
    double vx_min_e           = reader.GetReal("grid_electron", "vx_min", 0.0);
    double vy_min_e           = reader.GetReal("grid_electron", "vy_min", 0.0);
    double Lx_e               = reader.GetReal("grid_electron", "Lx", 1.0);
    double Ly_e               = reader.GetReal("grid_electron", "Ly", 1.0);
    double Lvx_e              = reader.GetReal("grid_electron", "Lvx", 1.0);
    double Lvy_e              = reader.GetReal("grid_electron", "Lvy", 1.0);

    double x_min_i            = reader.GetReal("grid_ion", "x_min", 0.0);
    double y_min_i            = reader.GetReal("grid_ion", "y_min", 0.0);
    double vx_min_i           = reader.GetReal("grid_ion", "vx_min", 0.0);
    double vy_min_i           = reader.GetReal("grid_ion", "vy_min", 0.0);
    double Lx_i               = reader.GetReal("grid_ion", "Lx", 1.0);
    double Ly_i               = reader.GetReal("grid_ion", "Ly", 1.0);
    double Lvx_i              = reader.GetReal("grid_ion", "Lvx", 1.0);
    double Lvy_i              = reader.GetReal("grid_ion", "Lvy", 1.0);

    int nx_intr               = reader.GetInteger("grid", "nx", 128);
    int ny_intr               = reader.GetInteger("grid", "ny", 128);
    int nvx_intr              = reader.GetInteger("grid", "nvx", 128);
    int nvy_intr              = reader.GetInteger("grid", "nvy", 128);
    int ngc                   = reader.GetInteger("grid", "ngc", 3);
    double dt                 = reader.GetReal("world", "dt", 1e-3);
    double total_time         = reader.GetReal("world", "total_time", 1.0);
    int total_steps           = reader.GetInteger("world", "total_steps", 1000);
    int diag_steps            = reader.GetInteger("world", "diag_steps", 10);
    std::string output_folder = reader.Get("output", "folder", "data/plasma_past_charged_cylinder");
    std::string output_prefix = reader.Get("output", "prefix", "output");

    Kokkos::printf("Input parameters:\n");
    Kokkos::printf("Phase space (x,y,vx,vy):\nElectron: [%f, %f, %f, %f]x[%f, %f, %f, %f]\nIon: [%f, %f, %f, %f]x[%f, "
                   "%f, %f, %f]\n",
                   x_min_e, y_min_e, vx_min_e, vy_min_e, x_min_e + Lx_e, y_min_e + Ly_e, vx_min_e + Lvx_e,
                   vy_min_e + Lvy_e, x_min_i, y_min_i, vx_min_i, vy_min_i, x_min_i + Lx_i, y_min_i + Ly_i,
                   vx_min_i + Lvx_i, vy_min_i + Lvy_i);
    Kokkos::printf("Grid size, interior (nx,ny,nvx,nvy): [%d, %d, %d, %d]\n", nx_intr, ny_intr, nvx_intr, nvy_intr);
    Kokkos::printf("Simulation control: dt: %f, total_time: %f, total_steps: %d, diag_steps: %d\n", dt, total_time,
                   total_steps, diag_steps);

    // all species share one spatial grid
    if (x_min_i != x_min_e || y_min_i != y_min_e || Lx_i != Lx_e || Ly_i != Ly_e) {
        std::cout << "Electrons and ions must share the spatial grid (x_min, y_min, Lx, Ly)\n";
        return 1;
    }
    Grid grid({nx_intr, ny_intr, nvx_intr, nvy_intr}, ngc, {x_min_e, y_min_e}, {Lx_e, Ly_e});
    Simulation sim(grid, 2, ElectronModel::Kinetic);
    auto& s = sim.state();
    s.dt = dt;
    const double v_th_i = Kokkos::sqrt(Ti / mi);
    s.set_species(electron, "e", me, -1.0, Te, {vx_min_e, vy_min_e}, {Lvx_e, Lvy_e});
    s.set_species(ion, "i", mi, 1.0, Ti, {vx_min_i * v_th_i, vy_min_i * v_th_i}, {Lvx_i * v_th_i, Lvy_i * v_th_i});

    Kokkos::Timer timer;
    const double phi_w = -Kokkos::log(Kokkos::sqrt(mi / (2 * Kokkos::numbers::pi * me)));
    initialize_plasma(sim, phi_w);
    bc::PotentialBCSpec potential{{Periodic}, {Periodic}, {Neumann, 0.0}, {Dirichlet, 0.0}};
    sim.add_hook(Stage::PotentialBC, std::make_shared<bc::PotentialBC>(potential));

    // Each solve uses the previous charge, then deposits the current flux for the
    // next solve. This includes the initial solve and samples f at the half step.
    auto charge = std::make_shared<SurfaceCharge>(phi_w / shape_factor);
    sim.add_hook(Stage::JumpConditions, charge->jump_conditions());
    sim.add_hook(Stage::JumpConditions, charge);
    sim.set_poisson_solver(std::make_shared<PoissonSolver1stOrder>(1e-6, 100000, 0.5));

    legacy::prepare_folder(output_folder);
    auto write = [&](double time) {
        Kokkos::printf("(Writer) Writing step %zu at time %f\n", s.step, time);
        sim.write(legacy::output_path(output_folder, output_prefix, s.step, total_steps), {"ni", "ne", "phi"});
    };
    Kokkos::printf("Step 0:\n");
    sim.initialize();
    write(0.0);
    for (int k = 1; k <= total_steps; ++k) {
        Kokkos::printf("Step %d:\n", k);
        sim.step();
        if (k % diag_steps == 0)
            write(k * dt);
    }
    if (total_steps % diag_steps != 0)
        write(total_time);
    Kokkos::printf("Total time taken: %f seconds\n", timer.seconds());
}
