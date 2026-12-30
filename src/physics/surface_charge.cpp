#include "physics/surface_charge.hpp"
#include <stdexcept>

SurfaceCharge::SurfaceCharge(double sigma0) : sigma_(std::make_shared<double>(sigma0)) {}

double SurfaceCharge::sigma() const { return *sigma_; }

std::shared_ptr<Hook> SurfaceCharge::jump_conditions() const {
    return make_hook([sigma = sigma_](State& s) {
        auto object_id = s.object_id;
        auto jump_a = s.jump_a;
        auto jump_b = s.jump_b;
        const double value = -*sigma;
        Kokkos::parallel_for(
            "SurfaceCharge::jump_conditions",
            Kokkos::MDRangePolicy({0, 0}, {object_id.extent_int(0), object_id.extent_int(1)}),
            KOKKOS_LAMBDA(int i, int j) {
                if (object_id(i, j) == target_object) {
                    jump_a(i, j) = 0.0;
                    jump_b(i, j) = value;
                }
            });
    }, "SurfaceCharge::jump_conditions");
}

void SurfaceCharge::apply(State& s) {
    auto f = s.f;
    auto eta = s.eta;
    auto object_id = s.object_id;
    auto species = s.species;
    const int nspecies = s.nspecies;
    const int g = s.grid.ngc;
    if (g < 1)
        throw std::invalid_argument("SurfaceCharge needs a ghost row below the domain");
    const double dx = s.grid.dx;
    auto [nx, ny, nvx, nvy] = s.grid.ncells;
    double current = 0.0;
    Kokkos::parallel_reduce(
        "SurfaceCharge", Kokkos::MDRangePolicy({g, g, g, g}, {nx - g, ny - g, nvx - g, nvy - g}),
        KOKKOS_LAMBDA(int i, int j, int iv, int jv, double& sum) {
            // Only the first plasma row above the interface contributes.
            if (object_id(i, j) != target_object || !(eta(i, j) > 0.0 && eta(i, j - 1) <= 0.0))
                return;
            for (int sp = 0; sp < nspecies; ++sp) {
                const auto& p = species(sp);
                const double vy = p.vy(jv, g);
                if (vy < 0.0)
                    sum += p.q * (-vy) * f(i, j, iv, jv, sp) * p.dvx * p.dvy * dx;
            }
        },
        current);
    *sigma_ += s.dt * current / s.grid.size[0];
}

DielectricCharge::DielectricCharge(int id, Field area, double total, double initial, bool uniform)
    : id_(id), area_(area), sigma_("sigma", area.extent(0), area.extent(1)),
      total_(total), uniform_(uniform) {
    if (!(total > 0.))
        throw std::invalid_argument("Dielectric needs a resolved interface inside the domain");
    auto sigma = sigma_;
    Kokkos::parallel_for("Initialize charge", Kokkos::MDRangePolicy({0, 0}, {area.extent_int(0), area.extent_int(1)}),
        KOKKOS_LAMBDA(int i, int j) {
            if (area(i, j) > 0.) sigma(i, j) = initial;
        });
}

void DielectricCharge::apply(State& s) {
    auto area = area_, sigma = sigma_, dq = s.deposited;
    const bool uniform = uniform_;
    double net = 0.;
    const auto cells = Kokkos::MDRangePolicy({0, 0}, {area.extent_int(0), area.extent_int(1)});
    if (uniform)
        Kokkos::parallel_reduce("Total deposited charge", cells,
            KOKKOS_LAMBDA(int i, int j, double& sum) {
                if (area(i, j) > 0.) sum += dq(i, j);
            }, net);
    const double increment = net / total_;
    Kokkos::parallel_for("Advance charge", cells, KOKKOS_LAMBDA(int i, int j) {
        if (area(i, j) > 0.) {
            sigma(i, j) += uniform ? increment : dq(i, j) / area(i, j);
            dq(i, j) = 0.;
        }
    });
}

void DielectricCharge::publish(State& s) const {
    auto area = area_, sigma = sigma_, jump = s.jump_b;
    auto owner = s.object_id;
    const int id = id_, nx = area.extent_int(0), ny = area.extent_int(1);
    // Both Poisson solvers interpolate jump data across cut edges. Extend
    // the solid-side samples to their immediate plasma neighbours.
    Kokkos::parallel_for("Publish charge", Kokkos::MDRangePolicy({1, 1}, {nx-1, ny-1}),
        KOKKOS_LAMBDA(int i, int j) {
            if (owner(i, j) != id) return;
            if (area(i, j) > 0.) {
                jump(i, j) = -sigma(i, j);
                return;
            }
            int n = (area(i-1,j)>0.) + (area(i+1,j)>0.) + (area(i,j-1)>0.) + (area(i,j+1)>0.);
            if (n)
                jump(i, j) = -(sigma(i-1,j) + sigma(i+1,j) + sigma(i,j-1) + sigma(i,j+1)) / n;
        });
}
