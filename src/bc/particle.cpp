#include "bc/particle.hpp"
#include <stdexcept>

namespace bc {

namespace detail {
// A spatial ghost slab, including corners. Its indices run in increasing grid order.
struct Slab {
    int i0, j0, nx, ny;
};

Slab ghost_slab(const Grid& grid, Side side) {
    const int nx = grid.ncells[0], ny = grid.ncells[1], g = grid.ngc;
    switch (side) {
    case Side::XLow:  return {0, 0, g, ny};
    case Side::XHigh: return {nx - g, 0, g, ny};
    case Side::YLow:  return {0, 0, nx, g};
    case Side::YHigh: return {0, ny - g, nx, g};
    }
    throw std::invalid_argument("Invalid boundary side");
}

void check_species(int sp, int count) {
    if (sp < 0 || sp >= count)
        throw std::out_of_range("Particle BC species index out of range");
}
} // namespace detail

ZeroInflow::ZeroInflow(Side side, int species) : side_(side), species_(species) {}

void ZeroInflow::apply(State& s) {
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

void ReflectingY::apply(State& s) {
    auto f = s.f;
    auto [nx, ny, nvx, nvy] = s.grid.ncells;
    const int g = s.grid.ngc, count = s.nspecies;
    if (ny < 3 * g)
        throw std::invalid_argument("Reflection requires at least ngc interior rows");
    Kokkos::parallel_for(
        "ReflectingY", Kokkos::MDRangePolicy({g, 0, g, g}, {nx - g, g, nvx - g, nvy - g}),
        KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
            for (int sp = 0; sp < count; ++sp) {
                f(i, j, iv, jv, sp) = f(i, 2 * g - 1 - j, iv, nvy - 1 - jv, sp);
                f(i, ny - 1 - j, iv, jv, sp) = f(i, ny - 2 * g + j, iv, nvy - 1 - jv, sp);
            }
        });
}

Periodic::Periodic(int axis) : axis_(axis) {
    if (axis != 0 && axis != 1)
        throw std::invalid_argument("Periodic axis must be 0 (x) or 1 (y)");
}

void Periodic::apply(State& s) {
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

AbsorbingWall::AbsorbingWall(int species) : species_(species) {}

void AbsorbingWall::apply(State& s) {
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

PrescribedInflow::PrescribedInflow(Side side, int species, Kokkos::View<double****> f_ghost)
    : side_(side), species_(species), profile_(f_ghost) {}

void PrescribedInflow::set_scale(double scale) { scale_ = scale; }

void PrescribedInflow::apply(State& s) {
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

ElectronInflowScale::ElectronInflowScale(Side side, int electron, int ion, bool wall_cutoff)
    : side_(side), electron_(electron), ion_(ion), wall_cutoff_(wall_cutoff) {
    if (wall_cutoff && side != Side::YHigh)
        throw std::invalid_argument("Wall cutoff requires y_high");
}

void ElectronInflowScale::apply(State& s) {
    const int e = electron_, ion = ion_;
    detail::check_species(e, s.nspecies);
    detail::check_species(ion, s.nspecies);
    const auto slab = detail::ghost_slab(s.grid, side_);
    const int g = s.grid.ngc;
    const bool x = side_ == Side::XLow || side_ == Side::XHigh;
    const bool low = side_ == Side::XLow || side_ == Side::YLow;
    const int edge = low ? g : s.grid.ncells[x ? 0 : 1] - g - 1;
    auto f = s.f;
    const bool cutoff = wall_cutoff_;
    const auto electron = s.species_h(e);
    auto n = s.n;
    auto phi = s.phi;
    Kokkos::parallel_for(
        "ElectronInflowScale", Kokkos::MDRangePolicy({slab.i0, slab.j0, g, g},
            {slab.i0 + slab.nx, slab.j0 + slab.ny, s.grid.ncells[2] - g, s.grid.ncells[3] - g}),
        KOKKOS_LAMBDA(int i, int j, int iv, int jv) {
            const int ii = x ? edge : i, jj = x ? j : edge;
            // A negative potential drop excludes all velocities.
            if (cutoff) {
                const double drop = phi(i, j) - phi(i, g);
                if (drop < 0. || electron.vy(jv, g) > Kokkos::sqrt(2 * drop / electron.m)) {
                    f(i, j, iv, jv, e) = 0.;
                    return;
                }
            }
            const double ne = n(ii, jj, e);
            const double ratio = ne > 0.0 ? n(ii, jj, ion) / ne : 1.0;
            f(i, j, iv, jv, e) *= Kokkos::exp(phi(i, j)) * ratio;
        });
}

} // namespace bc

void bc::ParticleFaces::apply(State& s) {
    const int sp = sp_, g = s.grid.ngc;
    detail::check_species(sp, s.nspecies);
    const auto p = s.species_h(sp);
    auto [nx, ny, nvx, nvy] = s.grid.ncells;
    auto f = s.f;
    auto kind = kinds;
    auto profile = profiles;
    // Enumerate each ghost once. Both coordinates map directly to the
    // interior, so corners never depend on the order of parallel writes.
    Kokkos::parallel_for("ParticleFaces",
        Kokkos::MDRangePolicy({0, 0, g, g}, {nx + ny - 2*g, 2*g, nvx-g, nvy-g}),
        KOKKOS_LAMBDA(int t, int k, int u, int v) {
            const int i = t < ny ? (k < g ? k : nx - 2*g + k) : g + t - ny;
            const int j = t < ny ? t : (k < g ? k : ny - 2*g + k);
            const int x = i < g ? 0 : i >= nx-g ? 1 : -1;
            const int y = j < g ? 2 : j >= ny-g ? 3 : -1;
            auto image = [&](int a, int n, int face) {
                if (face < 0) return a;
                if (kind[face] == Wrap)
                    return g + (a + n - g % n) % n;
                if (kind[face] == Reflecting)
                    return a < g ? 2*g-1-a : 2*(n+g)-1-a;
                return a < g ? g : n+g-1;
            };
            const int ii = image(i, nx-2*g, x), jj = image(j, ny-2*g, y);
            const int uu = x >= 0 && kind[x] == Reflecting ? nvx-1-u : u;
            const int vv = y >= 0 && kind[y] == Reflecting ? nvy-1-v : v;
            // A reservoir owns its corner with a mirror. X wins between reservoirs.
            const int face = x >= 0 && (kind[x] == Injecting || kind[x] == Absorbing) ? x : y;
            double value = f(ii, jj, uu, vv, sp);
            if (face >= 0 && (kind[face] == Injecting || kind[face] == Absorbing)) {
                const double speed = face < 2 ? p.vx(u, g) : p.vy(v, g);
                if (face % 2 ? speed < 0 : speed > 0) {
                    const int a = face == 1 ? i-nx+g : x >= 0 && kind[x] == Wrap ? ii : i;
                    const int b = face == 3 ? j-ny+g : y >= 0 && kind[y] == Wrap ? jj : j;
                    value = kind[face] == Absorbing ? 0. : profile[face](a, b, u-g, v-g);
                }
            }
            f(i, j, u, v, sp) = value;
        });
}
