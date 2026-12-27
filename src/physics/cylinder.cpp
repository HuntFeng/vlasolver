#include "physics/cylinder.hpp"
#include <stdexcept>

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
}

void CylinderCharge::publish(State& s) const {
    auto grid = s.grid;
    auto sigma = sigma_;
    const int nx = grid.ncells[0], ny = grid.ncells[1], bins = sigma.extent_int(0);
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
