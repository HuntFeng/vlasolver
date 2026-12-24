#pragma once
#include "hook.hpp"

namespace bc {

struct PotentialBCSpec {
    PoissonBCPair x_low{Neumann}, x_high{Neumann}, y_low{Neumann}, y_high{Neumann};
    bool object_dirichlet = false;
    double object_value = 0.0;
};

/** Stage::PotentialBC. First match wins: x low, x high, y low, y high, object, interior. */
class PotentialBC : public Hook {
  public:
    explicit PotentialBC(PotentialBCSpec spec) : spec_(spec) {}

    void set_object_value(double value) { spec_.object_value = value; }

    void apply(State& s) override {
        auto map = s.poisson_bc_map;
        auto eta = s.eta;
        const auto spec = spec_;
        const int nx = s.grid.ncells[0], ny = s.grid.ncells[1], g = s.grid.ngc;
        Kokkos::parallel_for(
            "PotentialBC", Kokkos::MDRangePolicy({0, 0}, {nx, ny}),
            KOKKOS_LAMBDA(int i, int j) {
                if (i < g)
                    map(i, j) = spec.x_low;
                else if (i >= nx - g)
                    map(i, j) = spec.x_high;
                else if (j < g)
                    map(i, j) = spec.y_low;
                else if (j >= ny - g)
                    map(i, j) = spec.y_high;
                else if (spec.object_dirichlet && eta(i, j) <= 0.0)
                    map(i, j) = PoissonBCPair(Dirichlet, spec.object_value);
                else
                    map(i, j) = PoissonBCPair(None);
            });
    }

  private:
    PotentialBCSpec spec_;
};

} // namespace bc
