#pragma once
#include "hook.hpp"

namespace bc {

enum class Side { XLow, XHigh, YLow, YHigh };

/** Zero f for velocities entering the domain from one side. Species -1 selects all species. */
class ZeroInflow : public Hook {
  public:
    explicit ZeroInflow(Side side, int species = -1);

    void apply(State& s) override;

  private:
    Side side_;
    int species_;
};

/** Reflect at both y faces on a symmetric vy grid. Leave x corners to the x hooks. */
class ReflectingY : public Hook {
  public:
    void apply(State& s) override;
};

/** Wrap both ghost layers on the selected spatial axis, including velocity ghosts and corners. */
class Periodic : public Hook {
  public:
    explicit Periodic(int axis);

    void apply(State& s) override;

  private:
    int axis_;
};

/** Suppress emission from inside the immersed object. Species -1 selects all species. */
class AbsorbingWall : public Hook {
  public:
    explicit AbsorbingWall(int species = -1);

    void apply(State& s) override;

  private:
    int species_;
};

/**
 * Replace a species' ghost distribution, including both signs of velocity (the profile
 * supplies any cutoff). Shape matches the corresponding slab of f: (ngc, ny, nvx, nvy)
 * or (nx, ngc, nvx, nvy) with full grid counts. Velocity ghosts are left untouched.
 */
class PrescribedInflow : public Hook {
  public:
    PrescribedInflow(Side side, int species, Kokkos::View<double****> f_ghost);

    void set_scale(double scale);

    void apply(State& s) override;

  private:
    Side side_;
    int species_;
    Kokkos::View<double****> profile_;
    double scale_ = 1.0;
};

/**
 * Apply after PrescribedInflow for electrons in normalized units (Te = 1, q = -1).
 * Multiply the zero-potential profile by exp(phi) in each ghost cell and by ni/ne
 * from the adjacent interior row or column. Before the first density calculation
 * only the potential factor applies. For y_high, wall_cutoff additionally limits
 * vy using the potential drop to the first interior row in the same column.
 */
class ElectronInflowScale : public Hook {
  public:
    ElectronInflowScale(Side side, int electron, int ion, bool wall_cutoff = false);

    void apply(State& s) override;

  private:
    Side side_;
    int electron_, ion_;
    bool wall_cutoff_;
};

/** One species, in x-low, x-high, y-low, y-high order. */
class ParticleFaces : public Hook {
  public:
    enum Kind { Open, Absorbing, Reflecting, Wrap, Injecting };
    Kokkos::Array<Kind, 4> kinds;
    Kokkos::Array<Kokkos::View<double****>, 4> profiles;
    explicit ParticleFaces(int species) : sp_(species) {}
    void apply(State& s) override;

  private:
    int sp_;
};
} // namespace bc
