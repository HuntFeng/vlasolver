#include "bc/potential.hpp"
#include "poisson_1st_order.hpp"
#include "vlasov.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class View>
auto host(const View& v) {
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
}

void test_boundary_sources() {
    constexpr int g = 3, nx = 8, ny = 6;
    State s(Grid({nx, ny, 2, 2}, g, {0, 0}, {nx, ny}), 1, ElectronModel::Kinetic);
    Kokkos::deep_copy(s.eta, 1.0);
    auto eta = host(s.eta);
    // The object touches the bottom face and includes the source for the lower left corner.
    for (int i = g; i <= g + 2; ++i)
        for (int j = g; j <= g + 1; ++j)
            eta(i, j) = -1;
    Kokkos::deep_copy(s.eta, eta);
    PoissonSolver1stOrder solver(1e-6, 1); // one sweep overwrites the fixed potential
    solver.setup(s);
    auto run = [&](PoissonBCType x, PoissonBCType y) {
        Kokkos::deep_copy(s.phi, 0.0);
        Kokkos::deep_copy(s.rho, 1.0);
        bc::PotentialBC({{x}, {x}, {y}, {y}, true, -7.0}).apply(s);
        solver.solve(s);
        auto phi = host(s.phi);
        check(phi(g + 1, g + 1) == -7.0, "wall potential");
        auto source = [=](int i, int n, PoissonBCType type) {
            if (i >= g && i < g + n)
                return i;
            if (type == Periodic)
                return i < g ? i + n : i - n;
            if (type == Symmetric)
                return i < g ? 2 * g - 1 - i : 2 * (g + n) - 1 - i;
            return i < g ? g + 1 : g + n - 2;
        };
        for (int i = 0; i < nx + 2 * g; ++i)
            for (int j = 0; j < ny + 2 * g; ++j)
                check(phi(i, j) == phi(source(i, nx, x), source(j, ny, y)), "incorrect potential ghost or corner");
    };
    run(Neumann, Neumann);
    run(Symmetric, Symmetric);
    run(Periodic, Neumann);
    run(Neumann, Periodic);
    run(Periodic, Periodic);
}
} // namespace

struct GhostReconstructionTest {
    static void run() {
        State s(Grid({32, 32, 2, 2}, 3, {0, 0}, {20, 20}), 1, ElectronModel::Kinetic);
        Vlasolver solver(s);
        auto eta = host(s.eta);
        auto fill = [&](auto surface) {
            for (int i = 0; i < s.grid.ncells[0]; ++i)
                for (int j = 0; j < s.grid.ncells[1]; ++j) {
                    auto [x, y] = s.grid.center(i, j);
                    eta(i, j) = surface(x, y);
                }
            Kokkos::deep_copy(s.eta, eta);
        };

        fill([](double x, double y) { return (x - 5) * (x - 5) + (y - 5) * (y - 5) - 4; });
        check(std::abs(solver.signed_distance(eta, 8, 9) - 3) < 1e-12, "exterior distance to circle");
        check(std::abs(solver.signed_distance(eta, 5, 5) + 2) < 1e-12, "distance at zero gradient");
        double xc, yc;
        solver.closest_point_fallback(eta, 5.6, 5.8, xc, yc);
        check(std::hypot(xc - 6.2, yc - 6.6) < 1e-7 && std::abs(std::hypot(xc - 5.6, yc - 5.8) - 1) < 1e-12,
              "interior projection onto circle");

        // The rough-wall quadrature point that used to oscillate for 100 iterations.
        // Its nearest arc is centred at (7.4, 0), where the cubic reproduces the quadratic.
        const double xq = 9.6875, yq = 4.0625 + 0.3125 * std::sqrt(0.6);
        const double expected = std::hypot(xq - 7.4, yq) - 1.2;
        auto reconstruct = [&](double perturbation) {
            fill([&](double x, double y) {
                double center = 2.6;
                for (int n = 0; n < 4; ++n) {
                    center = 2.6 + n * 4.8;
                    if (std::abs(x - center) <= 2.4)
                        break;
                }
                double u = x - center;
                return u * u + y * y - 1.2 * 1.2 + perturbation;
            });
            check(std::abs(solver.signed_distance(eta, xq, yq) - expected) < 1e-11, "rough-wall distance");
            // The left ghost samples make the cubic overshoot inside the plasma.
            check(solver.signed_distance(eta, 0.6954385408620365, 3.4375) > 2.0, "spurious interface near edge");
            solver.build_ghost_reconstruction();
        };
        reconstruct(0);
        auto in = host(solver.ghost_w_in);
        auto out = host(solver.ghost_w_out);
        auto count = host(solver.ghost_nstencil);
        auto stencil = host(solver.ghost_stencil);
        reconstruct(1.78e-15);
        auto in2 = host(solver.ghost_w_in);
        auto out2 = host(solver.ghost_w_out);
        auto count2 = host(solver.ghost_nstencil);
        auto stencil2 = host(solver.ghost_stencil);
        check(solver.n_ghost > 0 && solver.n_ghost == count.extent_int(0), "changed ghost count");
        for (int g = 0; g < solver.n_ghost; ++g) {
            check(count(g) >= 6 && count(g) == count2(g), "changed stencil size");
            for (int k = 0; k < count(g); ++k) {
                check(stencil(g, k, 0) == stencil2(g, k, 0) && stencil(g, k, 1) == stencil2(g, k, 1),
                      "changed stencil cell");
                check(std::abs(in(g, k) - in2(g, k)) < 1e-10, "unstable inflow weight");
                check(std::abs(out(g, k) - out2(g, k)) < 1e-10, "unstable outflow weight");
            }
        }
    }
};

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    try {
        test_boundary_sources();
        GhostReconstructionTest::run();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
