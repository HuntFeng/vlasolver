#include "grid.hpp"
#include "poisson_2nd_order.hpp"
#include "state.hpp"
#include "field_check.hpp"
#include <Kokkos_Core.hpp>
#include <cmath>


/**
 * Mimic Example 4.2 in Cho et al. (2019): irregular interface Gamma.
 *
 * Domain: [-1, 1]^2.
 * Interface: phi(x,y) = r - (0.5 + 0.15*sin(5*ang)) centered at (x0,y0).
 *
 * Solution:
 *   u^- = x^2 + y^2                                     if phi < 0
 *   u^+ = 0.1*(x^2+y^2)^2 - 0.01*log(2*sqrt(x^2+y^2))  if phi >= 0
 *
 * Source f = 4 inside, 16(x^2+y^2) outside.
 * Coefficients: beta^- = 1, beta^+ = 10.
 *
 * Jump conditions:
 *   [u]        = u^+ - u^-
 *   [beta u_n] = (4(x^2+y^2) - 0.1/(x^2+y^2) - 2)*(x*n_x + y*n_y)
 */
struct Errors {
    double potential, gradient;
};

Errors solve(int n) {
    constexpr int g = 3;
    const int width = n + 2 * g;
    Grid grid({n, n, 1, 1}, g, {-1., -1.}, {2., 2.});
    State s(grid, 1, ElectronModel::Boltzmann);
    auto eta = s.eta;
    Kokkos::deep_copy(s.eps_p, 10.);
    Kokkos::deep_copy(s.eps_m, 1.);
    Kokkos::MDRangePolicy domain({0, 0}, {width, width});
    Kokkos::parallel_for("Star interface", domain, KOKKOS_LAMBDA(int i, int j) {
        auto [x, y] = grid.center(i, j);
        double dx = x - 0.02 * Kokkos::sqrt(5.);
        double dy = y - 0.02 * Kokkos::sqrt(3.);
        double angle = Kokkos::atan2(dy, dx);
        eta(i, j) = Kokkos::sqrt(dx * dx + dy * dy) - (0.5 + 0.15 * Kokkos::sin(5. * angle));
    });
    s.update_normals();
    auto normal = s.normal;
    auto rho = s.rho;
    auto map = s.poisson_bc_map;
    auto a = s.jump_a, b = s.jump_b;
    Kokkos::parallel_for("Manufactured solution", domain, KOKKOS_LAMBDA(int i, int j) {
        auto [x, y] = grid.center(i, j);
        double r2 = x * x + y * y; // Even resolutions exclude the singular origin.
        double outside = 0.1 * r2 * r2 - 0.01 * Kokkos::log(2. * Kokkos::sqrt(r2));
        rho(i, j) = eta(i, j) < 0. ? -4. : -16. * r2;
        if (i < g || j < g || i >= width - g || j >= width - g)
            map(i, j) = PoissonBCPair(Dirichlet, outside);
        a(i, j) = outside - r2;
        b(i, j) = (4. * r2 - 0.1 / r2 - 2.) * (x * normal(i, j, 0) + y * normal(i, j, 1));
    });

    PoissonSolver2ndOrder solver;
    solver.setup(s);
    solver.solve(s);
    solver.compute_electric_field(s);

    auto phi_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.phi);
    auto E_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.E);
    auto eta_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), eta);
    double max_err_u = 0., max_err_du = 0.;
    for (int i = g; i < width - g; ++i) {
        for (int j = g; j < width - g; ++j) {
            auto [x, y] = grid.center(i, j);
            double r2 = x * x + y * y;
            bool inside = eta_h(i, j) < 0.;
            double u = inside ? r2 : 0.1 * r2 * r2 - 0.01 * std::log(2. * std::sqrt(r2));
            double coeff = inside ? 2. : 0.4 * r2 - 0.01 / r2;
            max_err_u = std::max(max_err_u, std::abs(phi_h(i, j) - u));
            double err = std::abs(E_h(i, j, 0) + x * coeff) + std::abs(E_h(i, j, 1) + y * coeff);
            max_err_du = std::max(max_err_du, err);
        }
    }
    Kokkos::printf("n=%d  max_err_u=%.3e  max_err_du=%.3e\n", n, max_err_u, max_err_du);

    auto ex = Kokkos::subview(E_h, Kokkos::ALL, Kokkos::ALL, 0);
    auto ey = Kokkos::subview(E_h, Kokkos::ALL, Kokkos::ALL, 1);
    if (n == 16) {
        check_field(phi_h, 22, 22, 111.86504469312322, 111.86801023609053, -0.0014827714836489333, 1.173901277402389);
        check_field(ex, 22, 22, -4.117107405261997, 66.41368132802361, -1.1352298306272615, 1.1270922360503943);
        check_field(ey, 22, 22, -3.230069870101244, 65.50469403471013, -1.1347547259291093, 0.8790511852693877);
    }
    if (n == 32) {
        check_field(phi_h, 38, 38, 202.27719581362084, 202.27719581362084, 0.0019212331557809455, 0.7030866563972568);
        check_field(ex, 38, 38, -20.34420406357897, 258.49344245652287, -1.3121085312696208, 1.0629166828700323);
        check_field(ey, 38, 38, -14.07354223718347, 258.9036863969936, -1.3128283903388303, 0.9385630912622516);
    }
    return {max_err_u, max_err_du};
}

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    auto coarse = solve(16);
    auto fine = solve(32);
    return !(4 * fine.potential < coarse.potential && 4 * fine.gradient < coarse.gradient);
}
