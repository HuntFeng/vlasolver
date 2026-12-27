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

/** Charge density on solid cells adjacent to plasma. Area is surface
 * length per unit depth. The simulation owns a separate hook per object. */
class DielectricCharge : public Hook {
  public:
    using Field = Kokkos::View<double**>;
    DielectricCharge(int id, Field area, double total, double initial, bool uniform);
    void apply(State& s) override;
    void publish(State& s) const;
    Field density() const { return sigma_; }

  private:
    int id_;
    Field area_, sigma_;
    double total_;
    bool uniform_;
};
