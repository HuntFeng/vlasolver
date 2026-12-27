#pragma once
#include "hook.hpp"

/** Quarter cylinder centered at the origin. Mirror the low faces, extrapolate
 * outflow and inject prescribed distributions at the high faces. The initial
 * potential supplies the fixed outer Dirichlet data. */
class QuarterDomain : public Hook {
  public:
    using Profile = Kokkos::View<double****>;
    QuarterDomain(int species, Profile right, Profile top);
    void setup(State& s) override;
    void apply(State& s) override;

  private:
    int species_;
    Profile right_, top_;
};

/** Integrate the net current onto a quarter cylinder in angular bins at each solve. */
class CylinderCharge : public Hook {
  public:
    CylinderCharge(double radius, double sigma0, int bins);
    void apply(State& s) override;

  private:
    double radius_;
    Kokkos::View<double*> sigma_, current_, count_;
};
