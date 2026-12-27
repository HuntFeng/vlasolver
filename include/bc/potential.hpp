#pragma once
#include "hook.hpp"

namespace bc {

struct PotentialBCSpec {
    PoissonBCPair x_low{Neumann}, x_high{Neumann}, y_low{Neumann}, y_high{Neumann};
    bool object_dirichlet = false;
    double object_value = 0.0;
    bool object_on_y_low = false;
};

/** Stage::PotentialBC. First match wins: x low, x high, y low, y high, object, interior.
 * object_on_y_low lets the object override the lower y face. */
class PotentialBC : public Hook {
  public:
    explicit PotentialBC(PotentialBCSpec spec);

    void set_object_value(double value);

    void apply(State& s) override;

  private:
    PotentialBCSpec spec_;
};

} // namespace bc
