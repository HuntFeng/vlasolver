#pragma once
#include "hook.hpp"

/** Integrate the net current onto a quarter cylinder in angular bins at step end. */
class CylinderCharge : public Hook {
  public:
    CylinderCharge(double radius, double sigma0, int bins);
    void apply(State& s) override;
    void publish(State& s) const;

  private:
    double radius_;
    Kokkos::View<double*> sigma_, current_, count_;
};
