#include "legacy.hpp"
#include "world.hpp"
#include "grid.hpp"
#include "poisson_1st_order.hpp"
#include <INIReader.h>
#include <Kokkos_Core.hpp>
#include <iostream>
#include <string>

struct ImmersedWorld : World<ImmersedWorld> {
    static constexpr double Y_WALL = 2.5;

    // all quantities are normalized by electron parameters. Species constants are
    // defined here (not read from the base m/q/T defaults) so quantities computed
    // in the member initializers below use the actual masses at construction time.
    static constexpr double me = 1.0;        // electron mass (normalization)
    static constexpr double mi = 2 * 1836.0; // ion mass (deuterium), normalized to me
    static constexpr double Te = 1.0;        // electron temperature (normalization)
    static constexpr double Ti = 0.1;        // ion temperature, normalized to Te

    double phi_w        = -Kokkos::log(Kokkos::sqrt(mi / (2 * Kokkos::numbers::pi * me))); // wall potential (estimate)
    double shape_factor = 2.5;             // initial potential shape factor
    double v_th_e       = Kokkos::sqrt(Te / me); // electron thermal velocity
    double v_th_i       = Kokkos::sqrt(Ti / mi); // ion thermal velocity
    double u0           = Kokkos::sqrt(Te / mi); // Bohm velocity

    // accumulated surface charge on the immersed interface
    // initial surface charge density
    // esimated by -(eps^+dphi/dy^+ - eps^-dphi/dy^-)
    double sigma_w = phi_w / shape_factor;

    ImmersedWorld(Grid& grid)
        : World<ImmersedWorld>(grid, 2, ElectronModel::Kinetic) {
        construct_surface();      // fill eta
        construct_permittivity(); // fill eps
        construct_normal_field(); // base method, reads eta
    }

    // Fill the surface field eta(i,j) = S(x,y) over the full domain (including ghost cells).
    void construct_surface() {
        auto& grid              = this->grid;
        auto [nx, ny, nvx, nvy] = grid.ncells;
        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0}, {nx, ny}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                auto [x, y] = grid.center(i, j);
                eta(i, j)   = y - Y_WALL;
            });
    }

    void construct_permittivity() {
        auto& eps_p             = this->eps_p;
        auto& eps_m             = this->eps_m;
        auto [nx, ny, nvx, nvy] = grid.ncells;
        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0}, {nx, ny}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                eps_p(i, j) = 1.0; // permittivity in the eta>0 region
                eps_m(i, j) = 4.0; // permittivity in the eta<0 region
            });
    }

    void initialize_distribution() {
        using Kokkos::exp;
        using Kokkos::pow;
        using Kokkos::sqrt;
        using Kokkos::numbers::pi;
        auto& grid              = this->grid;
        auto [nx, ny, nvx, nvy] = grid.ncells;
        int ngc                 = grid.ngc;

        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0}, {nx, ny}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                auto [x, y] = grid.center(i, j);
                phi(i, j)   = (eta(i, j) >= 0.0) ? phi_w * exp(-(y - Y_WALL) / shape_factor) : phi_w;
            });

        Kokkos::deep_copy(f, 0.0);
        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0, ngc, ngc}, {nx, ny, nvx - ngc, nvy - ngc}),
            KOKKOS_CLASS_LAMBDA(const int i, const int j, const int iv, const int jv) {
                // electron
                {
                    auto [x, y, vx, vy] = grid.center(i, j, iv, jv, species(0));
                    if (eta(i, j) >= 0.0) {
                        double v_ce = sqrt(2 * (phi(i, j) - phi_w) / species(0).m);
                        f(i, j, iv, jv, 0) =
                            (vy <= v_ce) ? exp(-(pow(vx, 2) + pow(vy, 2)) / (2.0 * pow(v_th_e, 2)) + phi(i, j)) /
                                               (2.0 * pi * pow(v_th_e, 2))
                                         : 0.0;
                    }
                };
                // ion
                {
                    auto [x, y, vx, vy] = grid.center(i, j, iv, jv, species(1));
                    if (eta(i, j) >= 0.0) {
                        double v_ci        = -sqrt(2 * Kokkos::abs(phi(i, j)) / species(1).m); // ion cutoff velocity
                        f(i, j, iv, jv, 1) = (vy <= v_ci)
                                                 ? exp(-(pow(vx, 2) + pow(sqrt(pow(vy, 2) - pow(v_ci, 2)) - u0, 2)) /
                                                       (2.0 * pow(v_th_i, 2))) /
                                                       (2.0 * pi * pow(v_th_i, 2))
                                                 : 0.0;
                    }
                };
            });

        // periodic boundary conditions for left and right boundaries
        Kokkos::deep_copy(
            Kokkos::subview(f, Kokkos::make_pair(0, ngc), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
            Kokkos::subview(f, Kokkos::make_pair(nx - 2 * ngc, nx - ngc), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                            Kokkos::ALL));
        Kokkos::deep_copy(
            Kokkos::subview(f, Kokkos::make_pair(nx - ngc, nx), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
            Kokkos::subview(f, Kokkos::make_pair(ngc, 2 * ngc), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
    };

    void particle_boundary_conditions() {
        using Kokkos::exp;
        using Kokkos::pow;
        using Kokkos::sqrt;
        using Kokkos::numbers::pi;
        auto& grid              = this->grid;
        auto [nx, ny, nvx, nvy] = grid.ncells;
        int ngc                 = grid.ngc;

        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0, ngc, ngc}, {nx, ny, nvx - ngc, nvy - ngc}),
            KOKKOS_CLASS_LAMBDA(const int i, const int j, const int iv, const int jv) {
                // electron
                {
                    auto [x, y, vx, vy] = grid.center(i, j, iv, jv, species(0));
                    double n1           = normal(i, j, 0);
                    double n2           = normal(i, j, 1);
                    double v_ce         = sqrt(2 * (0.0 - phi_w) / species(0).m); // electron cutoff velocity
                    if (j < ngc && vy > 0.0) {
                        f(i, j, iv, jv, 0) = 0.0; // bottom domain boundary, zero-inflow
                    } else if (eta(i, j) < 0.0 && vx * n1 + vy * n2 > 0.0) {
                        f(i, j, iv, jv, 0) = 0.0; // immersed wall absorbs, emits nothing back into the plasma
                    } else if (j >= ny - ngc) {
                        // FIXME: injection control for electron to eliminate the ion density bump near injection region
                        // but this makes the simulation hard to stabilize because it changes the charge deposited on
                        // the interface
                        double ne = (n(i, ny - ngc - 1, 0) > 0.0) ? n(i, ny - ngc - 1, 1) / n(i, ny - ngc - 1, 0) : 1.0;
                        f(i, j, iv, jv, 0) =
                            (vy <= v_ce) ? exp(-(pow(vx, 2) + pow(vy, 2)) / (2.0 * pow(v_th_e, 2)) + phi(i, j)) /
                                               (2.0 * pi * pow(v_th_e, 2)) * ne
                                         : 0.0;
                    }
                };
                // ion
                {
                    auto [x, y, vx, vy] = grid.center(i, j, iv, jv, species(1));
                    double n1           = normal(i, j, 0);
                    double n2           = normal(i, j, 1);
                    double v_ci         = 0.0; // ion cutoff velocity, since phi(top) = 0
                    if (j < ngc && vy > 0.0) {
                        f(i, j, iv, jv, 1) = 0.0; // bottom domain boundary, zero-inflow
                    } else if (eta(i, j) < 0.0 && vx * n1 + vy * n2 > 0.0) {
                        f(i, j, iv, jv, 1) = 0.0; // immersed wall absorbs, emits nothing back into the plasma
                    } else if (j >= ny - ngc) {
                        f(i, j, iv, jv, 1) = (vy <= v_ci)
                                                 ? exp(-(pow(vx, 2) + pow(sqrt(pow(vy, 2) - pow(v_ci, 2)) - u0, 2)) /
                                                       (2.0 * pow(v_th_i, 2))) /
                                                       (2.0 * pi * pow(v_th_i, 2))
                                                 : 0.0;
                    }
                };
            });

        // periodic boundary conditions for left and right boundaries
        Kokkos::deep_copy(
            Kokkos::subview(f, Kokkos::make_pair(0, ngc), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
            Kokkos::subview(f, Kokkos::make_pair(nx - 2 * ngc, nx - ngc), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                            Kokkos::ALL));
        Kokkos::deep_copy(
            Kokkos::subview(f, Kokkos::make_pair(nx - ngc, nx), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
            Kokkos::subview(f, Kokkos::make_pair(ngc, 2 * ngc), Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
    };

    void potential_boundary_conditions() {
        auto& grid              = this->grid;
        auto [nx, ny, nvx, nvy] = grid.ncells;
        int ngc                 = grid.ngc;
        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0}, {nx, ny}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                if (i < ngc || i >= nx - ngc)
                    poisson_bc_map(i, j) = PoissonBCPair(PoissonBCType::Periodic);
                else if (j >= ny - ngc)
                    poisson_bc_map(i, j) = PoissonBCPair(PoissonBCType::Dirichlet, 0.0);
                else if (j < ngc)
                    poisson_bc_map(i, j) = PoissonBCPair(PoissonBCType::Neumann, 0.0);
                else
                    poisson_bc_map(i, j) = PoissonBCPair(PoissonBCType::None);
            });
    }

    /**
     * Add the wall-normal charge flux of the current f over one dt to sigma_w. Called once per
     * field solve, after jump_b has been filled, so each solve sees the charge accumulated up to
     * the previous one (the order the old solver used). Becomes the SurfaceCharge built-in (1.4).
     */
    void accumulate_surface_charge() {
        auto& grid              = this->grid;
        auto [nx, ny, nvx, nvy] = grid.ncells;
        int ngc                 = grid.ngc;
        double flux                       = 0.0;
        Kokkos::parallel_reduce(
            Kokkos::MDRangePolicy({ngc, ngc, ngc, ngc}, {nx - ngc, ny - ngc, nvx - ngc, nvy - ngc}),
            KOKKOS_CLASS_LAMBDA(const int i, const int j, const int iv, const int jv, double& acc) {
                // keep only the first fluid row above the interface
                if (!(eta(i, j) > 0.0 && eta(i, j - 1) <= 0.0))
                    return;

                for (int s = 0; s < 2; ++s) {
                    auto [_xc, _yc, _vx, vy]  = grid.center(i, j, iv, jv, species(s));
                    auto [_dx, _dy, dvx, dvy] = grid.spacing(species(s));
                    if (vy < 0.0)
                        acc += species(s).q * (-vy) * f(i, j, iv, jv, s) * dvx * dvy;
                }
            },
            flux);
        // divided by nx_intr because this is a 1D problem intrinsically
        sigma_w += flux * dt / grid.ncells_interior[0];
    }

    void poisson_jump_conditions() {
        auto [nx, ny, nvx, nvy] = grid.ncells;
        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0}, {nx, ny}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                jump_a(i, j) = 0.0;      // no jump in the potential across the interface
                jump_b(i, j) = -sigma_w; // jump in the normal derivative from accumulated surface charge
            });
        accumulate_surface_charge();
    }
};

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

    double Te     = ImmersedWorld::Te;     // electron temperature
    double Ti     = ImmersedWorld::Ti;     // ion temperature normalized to Te
    double me     = ImmersedWorld::me;     // electron mass
    double mi     = ImmersedWorld::mi;     // ion mass, normalized to me
    double v_th_e = Kokkos::sqrt(Te / me); // electron thermal velocity
    double v_th_i = Kokkos::sqrt(Ti / mi); // ion thermal velocity, normalized to v_th_e
    double u0     = Kokkos::sqrt(Te / mi); // Bohm velocity, normalized to v_th_e

    // all species share one spatial grid
    if (x_min_i != x_min_e || y_min_i != y_min_e || Lx_i != Lx_e || Ly_i != Ly_e) {
        std::cout << "Electrons and ions must share the spatial grid (x_min, y_min, Lx, Ly)\n";
        return 1;
    }
    Grid grid({nx_intr, ny_intr, nvx_intr, nvy_intr}, ngc, {x_min_e, y_min_e}, {Lx_e, Ly_e});
    ImmersedWorld world(grid);
    world.set_species(0, "e", me, -1.0, Te, {vx_min_e, vy_min_e}, {Lvx_e, Lvy_e}); // electrons
    world.set_species(1, "i", mi, 1.0, Ti, {vx_min_i * v_th_i, vy_min_i * v_th_i},
                      {Lvx_i * v_th_i, Lvy_i * v_th_i}); // ions
    world.dt          = dt;                                  // time step size
    world.total_time  = total_time;                          // total simulation time
    world.total_steps = total_steps;                         // number of total_steps
    world.diag_steps  = diag_steps;                          // number of steps between diagnostics
    world.v_th_e      = v_th_e;
    world.v_th_i      = v_th_i;
    world.u0          = u0;

    auto poisson_solver = std::make_shared<PoissonSolver1stOrder>(1e-6, 1e5, 0.5); // set lower relaxation for convergence

    Kokkos::Timer timer;
    double start_time = timer.seconds();
    legacy::run(world, poisson_solver, output_folder, output_prefix, {"ni", "ne", "phi"});
    double end_time = timer.seconds();
    Kokkos::printf("Total time taken: %f seconds\n", end_time - start_time);
}
