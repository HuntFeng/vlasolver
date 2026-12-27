#include "physics/cylinder.hpp"
#include <stdexcept>

QuarterDomain::QuarterDomain(int species, Profile right, Profile top)
    : species_(species), right_(right), top_(top) {}

void QuarterDomain::setup(State& s) {
    auto [nx, ny, nvx, nvy] = s.grid.ncells;
    const int g = s.grid.ngc;
    if (species_ < 0 || species_ >= s.nspecies || nx < 3 * g || ny < 3 * g)
        throw std::invalid_argument("Invalid quarter domain species or grid");
    auto matches = [=](const Profile& p, int x, int y) {
        return p.extent_int(0) == x && p.extent_int(1) == y &&
               p.extent_int(2) == nvx - 2 * g && p.extent_int(3) == nvy - 2 * g;
    };
    if (!matches(right_, g, ny) || !matches(top_, nx, g))
        throw std::invalid_argument("Quarter domain profiles need spatial ghosts and interior velocities");
    auto map = s.poisson_bc_map;
    auto phi = s.phi;
    Kokkos::parallel_for("QuarterDomain::potential", Kokkos::MDRangePolicy({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(int i, int j) {
            if (i >= nx - g || j >= ny - g)
                map(i, j) = PoissonBCPair(Dirichlet, phi(i, j));
            else if (i < g || j < g)
                map(i, j) = PoissonBCPair(Symmetric);
            else
                map(i, j) = PoissonBCPair(None);
        });
}

void QuarterDomain::apply(State& s) {
    auto [nx, ny, nvx, nvy] = s.grid.ncells;
    const int g = s.grid.ngc, sp = species_;
    auto p = s.species_h(sp);
    auto f = s.f;
    auto right = right_, top = top_;
    Kokkos::parallel_for("QuarterDomain::particles",
        Kokkos::MDRangePolicy({0, 0, g, g}, {nx, ny, nvx - g, nvy - g}),
        KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
            bool high_x = i >= nx - g, high_y = j >= ny - g;
            if (i >= g && j >= g && !high_x && !high_y)
                return;
            // The right face owns the upper right corner. Read only interior cells.
            if (high_x && p.vx(iv, g) < 0.)
                f(i, j, iv, jv, sp) = right(i - nx + g, j, iv - g, jv - g);
            else if (!high_x && high_y && p.vy(jv, g) < 0.)
                f(i, j, iv, jv, sp) = top(i, j - ny + g, iv - g, jv - g);
            else {
                int ii = high_x ? nx - g - 1 : (i < g ? 2 * g - 1 - i : i);
                int jj = high_y ? ny - g - 1 : (j < g ? 2 * g - 1 - j : j);
                f(i, j, iv, jv, sp) = f(ii, jj, i < g ? nvx - 1 - iv : iv, j < g ? nvy - 1 - jv : jv, sp);
            }
        });
}

CylinderCharge::CylinderCharge(double radius, double sigma0, int bins) : radius_(radius) {
    if (radius <= 0 || bins < 2)
        throw std::invalid_argument("CylinderCharge requires positive radius and at least two bins");
    sigma_ = Kokkos::View<double*>("sigma", bins);
    current_ = Kokkos::View<double*>("current", bins);
    count_ = Kokkos::View<double*>("count", bins);
    Kokkos::deep_copy(sigma_, sigma0);
}

namespace {
KOKKOS_INLINE_FUNCTION
double angular_bin(double x, double y, int bins) {
    return Kokkos::atan2(Kokkos::abs(y), Kokkos::abs(x)) / (Kokkos::numbers::pi / 2.) * bins;
}
}

void CylinderCharge::apply(State& s) {
    auto grid = s.grid;
    auto [nx, ny, nvx, nvy] = grid.ncells;
    const int g = grid.ngc, bins = sigma_.extent_int(0), nspecies = s.nspecies;
    auto sigma = sigma_, current = current_, count = count_;
    auto eta = s.eta;
    auto normal = s.normal;
    auto species = s.species;
    auto f = s.f;
    const double radius = radius_;
    Kokkos::deep_copy(current, 0.);
    Kokkos::deep_copy(count, 0.);
    Kokkos::parallel_for("CylinderCharge::current",
        Kokkos::MDRangePolicy({g, g}, {nx - g, ny - g}), KOKKOS_LAMBDA(int i, int j) {
            if (eta(i, j) <= 0. || (eta(i - 1, j) > 0. && eta(i + 1, j) > 0. &&
                                  eta(i, j - 1) > 0. && eta(i, j + 1) > 0.))
                return;
            auto [x, y] = grid.center(i, j);
            double flux = 0.;
            // Both signs contribute. Scale the net radial current from r back to the wall.
            for (int sp = 0; sp < nspecies; ++sp) {
                auto p = species(sp);
                for (int iv = g; iv < nvx - g; ++iv)
                    for (int jv = g; jv < nvy - g; ++jv) {
                        double vn = p.vx(iv, g) * normal(i, j, 0) + p.vy(jv, g) * normal(i, j, 1);
                        flux -= p.q * vn * f(i, j, iv, jv, sp) * p.dvx * p.dvy;
                    }
            }
            int b = Kokkos::min(int(angular_bin(x, y, bins)), bins - 1);
            Kokkos::atomic_add(&current(b), flux * Kokkos::sqrt(x * x + y * y) / radius);
            Kokkos::atomic_add(&count(b), 1.);
        });

    // Interpolate empty bins on coarse grids, extending evenly at symmetry planes.
    auto charge = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sigma);
    auto flux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), current);
    auto cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), count);
    int last = -1;
    for (int b = 0; b < bins; ++b) {
        if (!cells(b))
            continue;
        charge(b) += s.dt * flux(b) / cells(b);
        for (int k = last + 1; k < b; ++k)
            charge(k) = last < 0 ? charge(b) : charge(last) + (charge(b) - charge(last)) * (k - last) / (b - last);
        last = b;
    }
    if (last < 0)
        throw std::runtime_error("No plasma cells adjacent to cylinder");
    for (int b = last + 1; b < bins; ++b)
        charge(b) = charge(last);
    Kokkos::deep_copy(sigma, charge);

    auto jump = s.jump_b;
    Kokkos::parallel_for("CylinderCharge::jump", Kokkos::MDRangePolicy({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(int i, int j) {
            auto [x, y] = grid.center(i, j);
            double t = Kokkos::clamp(angular_bin(x, y, bins) - 0.5, 0., bins - 1.);
            int b = Kokkos::min(int(t), bins - 2);
            double w = t - b;
            jump(i, j) = -((1. - w) * sigma(b) + w * sigma(b + 1));
        });
}
