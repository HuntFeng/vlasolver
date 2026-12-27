#pragma once
#include "hook.hpp"

/**
 * Uniform surface charge density on a horizontal immersed wall with plasma above it.
 * Register the charge itself at StepEnd and its jump_conditions() at JumpConditions.
 * The two hooks share the scalar so either may outlive the caller's handle.
 */
class SurfaceCharge : public Hook {
  public:
    explicit SurfaceCharge(double sigma0);

    double sigma() const;

    std::shared_ptr<Hook> jump_conditions() const;

    void apply(State& s) override;

  private:
    static constexpr int target_object = 0;
    std::shared_ptr<double> sigma_;
};
