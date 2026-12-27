#include "bc/particle.hpp"
#include "field_check.hpp"
#include "simulation.hpp"

struct Errors {
    double wall, middle;
};

void velocity_ghosts(State& s) {
    auto [nx, ny, nvx, nvy] = s.grid.ncells;
    auto f = s.f;
    const int g = s.grid.ngc;
    Kokkos::parallel_for("Periodic vx", Kokkos::MDRangePolicy({0, 0, 0, 0}, {nx, ny, g, nvy}),
        KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
            f(i, j, iv, jv, 0) = f(i, j, nvx - 2 * g + iv, jv, 0);
            f(i, j, nvx - g + iv, jv, 0) = f(i, j, g + iv, jv, 0);
        });
    // With a single vy cell, the layers overlap. Preserve the original ascending
    // copy order within each column without racing adjacent ghost writes.
    Kokkos::parallel_for("Periodic vy", Kokkos::MDRangePolicy({0, 0, 0}, {nx, ny, nvx}),
        KOKKOS_LAMBDA(int i, int j, int iv) {
            for (int jv = 0; jv < g; ++jv) {
                f(i, j, iv, jv, 0) = f(i, j, iv, jv + 1, 0);
                f(i, j, iv, g + 1 + jv, 0) = f(i, j, iv, g + jv, 0);
            }
        });
}

Errors advect(int n) {
    constexpr int g = 3;
    Grid grid({2 * n, n, 10, 1}, g, {0., 0.}, {1., 0.5});
    Simulation sim(grid, 1, ElectronModel::Boltzmann);
    auto& s = sim.state();
    s.set_species(0, "i", 1., 1., 1., {-0.05, -0.5}, {1., 1.});
    s.dt = grid.dx;
    auto [nx, ny, nvx, nvy] = grid.ncells;
    auto eta = s.eta;
    auto f = s.f;
    auto p = s.species_h(0);
    Kokkos::parallel_for("Gaussian pulse", Kokkos::MDRangePolicy({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(int i, int j) {
            auto [x, y] = grid.center(i, j);
            eta(i, j) = (x - 0.375) * (x - 0.375) + y * y - 0.125 * 0.125;
            if (eta(i, j) > 0.)
                f(i, j, g + 1, g, 0) = Kokkos::exp(-Kokkos::pow((x - 0.2) / 0.05, 2)) / (p.dvx * p.dvy);
        });
    for (int axis : {0, 1})
        sim.add_hook(Stage::ParticleBC, std::make_shared<bc::Periodic>(axis));
    sim.add_hook(Stage::ParticleBC, make_hook(velocity_ghosts));
    auto density = [&] {
        return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
            Kokkos::subview(s.n, Kokkos::ALL, Kokkos::ALL, 0));
    };
    sim.initialize();
    if (n == 16)
        check_field(density(), 38, 22, 61.15324324163056, 61.15324324163056, 0.0, 0.9961013694701175);
    sim.advance(2 * n);
    auto ni = density();
    if (n == 16)
        check_field(ni, 38, 22, 44.75630842107305, 44.75630842107305, 0.0, 0.7742813766576767);

    auto error = [&](int j) {
        double maximum = 0.;
        for (int i = g; i < nx - g; ++i) {
            auto [x, y] = grid.center(i, j);
            double exact = std::exp(-std::pow((x - 0.3) / 0.05, 2));
            if ((x - 0.375) * (x - 0.375) + y * y <= 0.125 * 0.125 || (x > 0.375 && y <= 0.125))
                exact = 0.;
            if (!std::isfinite(ni(i, j)))
                throw std::runtime_error("Nonfinite density");
            maximum = std::max(maximum, std::abs(ni(i, j) - exact));
        }
        return maximum;
    };
    Errors result{error(g), error(g + n / 2)};
    Kokkos::printf("n=%d wall=%e middle=%e\n", n, result.wall, result.middle);
    return result;
}

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    auto coarse = advect(16);
    auto medium = advect(32);
    auto fine = advect(64);
    return !(medium.wall < coarse.wall && medium.middle < coarse.middle &&
             2 * fine.wall < medium.wall && 2 * fine.middle < medium.middle);
}
