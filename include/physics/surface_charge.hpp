#pragma once
#include "hook.hpp"
#include <stdexcept>

/**
 * Uniform surface charge density on a horizontal immersed wall with plasma above it.
 * Register the charge itself at StepEnd and its jump_conditions() at JumpConditions.
 * The two hooks share the scalar so either may outlive the caller's handle.
 */
class SurfaceCharge : public Hook {
  public:
    explicit SurfaceCharge(double sigma0) : sigma_(std::make_shared<double>(sigma0)) {}

    double sigma() const { return *sigma_; }

    std::shared_ptr<Hook> jump_conditions() const {
        return make_hook([sigma = sigma_](State& s) {
            Kokkos::deep_copy(s.jump_a, 0.0);
            Kokkos::deep_copy(s.jump_b, -*sigma);
        }, "SurfaceCharge::jump_conditions");
    }

    void apply(State& s) override {
        auto f = s.f;
        auto eta = s.eta;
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
                if (!(eta(i, j) > 0.0 && eta(i, j - 1) <= 0.0))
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

  private:
    std::shared_ptr<double> sigma_;
};
