#pragma once
#include <Kokkos_Core.hpp>

/**
 * Physical properties and velocity grid of one kinetic species. Plain data, so it can be read
 * inside kernels (State::species on the device, State::species_h on the host).
 */
struct SpeciesParams {
    double m = 1.0; // mass (normalized)
    double q = 1.0; // charge number
    double T = 1.0; // temperature (normalized)

    double vx0 = 0.0, vy0 = 0.0; // velocity grid origin (lower edge of the first interior cell)
    double Lvx = 1.0, Lvy = 1.0; // velocity grid extent of the interior
    double dvx = 1.0, dvy = 1.0; // velocity cell size

    /// Cell-centre x-velocity of velocity cell iv (ngc = ghost width of the grid)
    KOKKOS_INLINE_FUNCTION
    double vx(int iv, int ngc) const { return vx0 + (iv - ngc) * dvx + dvx / 2.0; }

    /// Cell-centre y-velocity of velocity cell jv (ngc = ghost width of the grid)
    KOKKOS_INLINE_FUNCTION
    double vy(int jv, int ngc) const { return vy0 + (jv - ngc) * dvy + dvy / 2.0; }
};
