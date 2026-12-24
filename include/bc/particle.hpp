#pragma once
#include "hook.hpp"
#include <stdexcept>

namespace bc {

enum class Side { XLow, XHigh, YLow, YHigh };

namespace detail {
// A spatial ghost slab, including corners. Its indices run in increasing grid order.
struct Slab {
    int i0, j0, nx, ny;
};

inline Slab ghost_slab(const Grid& grid, Side side) {
    const int nx = grid.ncells[0], ny = grid.ncells[1], g = grid.ngc;
    switch (side) {
    case Side::XLow:  return {0, 0, g, ny};
    case Side::XHigh: return {nx - g, 0, g, ny};
    case Side::YLow:  return {0, 0, nx, g};
    case Side::YHigh: return {0, ny - g, nx, g};
    }
    throw std::invalid_argument("Invalid boundary side");
}

inline void check_species(int sp, int count) {
    if (sp < 0 || sp >= count)
        throw std::out_of_range("Particle BC species index out of range");
}
} // namespace detail

/** Zero f for velocities entering the domain from one side. Species -1 selects all species. */
class ZeroInflow : public Hook {
  public:
    explicit ZeroInflow(Side side, int species = -1) : side_(side), species_(species) {}

    void apply(State& s) override {
        if (species_ != -1)
            detail::check_species(species_, s.nspecies);
        const auto slab = detail::ghost_slab(s.grid, side_);
        const bool x = side_ == Side::XLow || side_ == Side::XHigh;
        const bool low = side_ == Side::XLow || side_ == Side::YLow;
        const int g = s.grid.ngc;
        const int first = species_ == -1 ? 0 : species_;
        const int end = species_ == -1 ? s.nspecies : species_ + 1;
        auto f = s.f;
        auto species = s.species;
        Kokkos::parallel_for(
            "ZeroInflow", Kokkos::MDRangePolicy({0, 0, g, g},
                {slab.nx, slab.ny, s.grid.ncells[2] - g, s.grid.ncells[3] - g}),
            KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
                for (int sp = first; sp < end; ++sp) {
                    double v = x ? species(sp).vx(iv, g) : species(sp).vy(jv, g);
                    if (low ? v > 0.0 : v < 0.0)
                        f(slab.i0 + i, slab.j0 + j, iv, jv, sp) = 0.0;
                }
            });
    }

  private:
    Side side_;
    int species_;
};

/** Wrap both ghost layers on the selected spatial axis, including velocity ghosts and corners. */
class Periodic : public Hook {
  public:
    explicit Periodic(int axis) : axis_(axis) {
        if (axis != 0 && axis != 1)
            throw std::invalid_argument("Periodic axis must be 0 (x) or 1 (y)");
    }

    void apply(State& s) override {
        auto f = s.f;
        const bool x = axis_ == 0;
        const int g = s.grid.ngc, n = s.grid.ncells_interior[axis_];
        const int shift = n - g % n;
        const int nspecies = s.nspecies;
        auto [nx, ny, nvx, nvy] = s.grid.ncells;
        Kokkos::parallel_for(
            "Periodic", Kokkos::MDRangePolicy({0, 0, 0, 0}, {2 * g, x ? ny : nx, nvx, nvy}),
            KOKKOS_LAMBDA(int k, int t, int iv, int jv) {
                const int dst = k < g ? k : k + n;
                // Always read the interior, even when it is narrower than the ghost layer.
                const int src = g + (k + shift) % n;
                for (int sp = 0; sp < nspecies; ++sp)
                    f(x ? dst : t, x ? t : dst, iv, jv, sp) = f(x ? src : t, x ? t : src, iv, jv, sp);
            });
    }

  private:
    int axis_;
};

/** Suppress emission from inside the immersed object. Species -1 selects all species. */
class AbsorbingWall : public Hook {
  public:
    explicit AbsorbingWall(int species = -1) : species_(species) {}

    void apply(State& s) override {
        if (species_ != -1)
            detail::check_species(species_, s.nspecies);
        const int first = species_ == -1 ? 0 : species_;
        const int end = species_ == -1 ? s.nspecies : species_ + 1;
        auto f = s.f;
        auto species = s.species;
        auto eta = s.eta;
        auto normal = s.normal;
        auto [nx, ny, nvx, nvy] = s.grid.ncells;
        const int g = s.grid.ngc;
        Kokkos::parallel_for(
            "AbsorbingWall", Kokkos::MDRangePolicy({0, 0, g, g}, {nx, ny, nvx - g, nvy - g}),
            KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
                if (eta(i, j) >= 0.0)
                    return;
                for (int sp = first; sp < end; ++sp) {
                    const auto& p = species(sp);
                    if (p.vx(iv, g) * normal(i, j, 0) + p.vy(jv, g) * normal(i, j, 1) > 0.0)
                        f(i, j, iv, jv, sp) = 0.0;
                }
            });
    }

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
    PrescribedInflow(Side side, int species, Kokkos::View<double****> f_ghost)
        : side_(side), species_(species), profile_(f_ghost) {}

    void set_scale(double scale) { scale_ = scale; }

    void apply(State& s) override {
        const int sp = species_;
        detail::check_species(sp, s.nspecies);
        const auto slab = detail::ghost_slab(s.grid, side_);
        const int g = s.grid.ngc, nvx = s.grid.ncells[2], nvy = s.grid.ncells[3];
        auto profile = profile_;
        if (profile.extent_int(0) != slab.nx || profile.extent_int(1) != slab.ny ||
            profile.extent_int(2) != nvx || profile.extent_int(3) != nvy)
            throw std::invalid_argument("PrescribedInflow profile must match the ghost slab");
        auto f = s.f;
        const double scale = scale_;
        Kokkos::parallel_for(
            "PrescribedInflow", Kokkos::MDRangePolicy({0, 0, g, g}, {slab.nx, slab.ny, nvx - g, nvy - g}),
            KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
                f(slab.i0 + i, slab.j0 + j, iv, jv, sp) = scale * profile(i, j, iv, jv);
            });
    }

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
 * only the potential factor applies.
 */
class ElectronInflowScale : public Hook {
  public:
    ElectronInflowScale(Side side, int electron, int ion) : side_(side), electron_(electron), ion_(ion) {}

    void apply(State& s) override {
        const int e = electron_, ion = ion_;
        detail::check_species(e, s.nspecies);
        detail::check_species(ion, s.nspecies);
        const auto slab = detail::ghost_slab(s.grid, side_);
        const int g = s.grid.ngc;
        const bool x = side_ == Side::XLow || side_ == Side::XHigh;
        const bool low = side_ == Side::XLow || side_ == Side::YLow;
        const int edge = low ? g : s.grid.ncells[x ? 0 : 1] - g - 1;
        auto f = s.f;
        auto n = s.n;
        auto phi = s.phi;
        Kokkos::parallel_for(
            "ElectronInflowScale", Kokkos::MDRangePolicy({slab.i0, slab.j0, g, g},
                {slab.i0 + slab.nx, slab.j0 + slab.ny, s.grid.ncells[2] - g, s.grid.ncells[3] - g}),
            KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
                const int ii = x ? edge : i, jj = x ? j : edge;
                const double ne = n(ii, jj, e);
                const double ratio = ne > 0.0 ? n(ii, jj, ion) / ne : 1.0;
                f(i, j, iv, jv, e) *= Kokkos::exp(phi(i, j)) * ratio;
            });
    }

  private:
    Side side_;
    int electron_, ion_;
};

} // namespace bc
