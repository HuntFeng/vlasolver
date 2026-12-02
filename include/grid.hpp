#pragma once
#include "species.hpp"
#include <Kokkos_Core.hpp>

const int DIM = 4; // Number of dimensions in the Vlasov solver

/**
 * Grid holds what every species shares: cell counts in the 4D phase space (x, y, vx, vy),
 * including the velocity counts nvx, nvy (f is one array for all species), the ghost width,
 * and the spatial origin/size. Each species has its own velocity grid (origin and spacing),
 * stored in its SpeciesParams. Small and trivially copyable, so kernels capture it by value.
 */
struct Grid {
    int ngc;                                 // number of ghost cells on each side
    Kokkos::Array<int, DIM> ncells;          // number of all cells in each dimension (nx, ny, nvx, nvy)
    Kokkos::Array<int, DIM> ncells_interior; // number of interior cells in each dimension
    Kokkos::Array<double, 2> origin;         // spatial origin (lower edge of the first interior cell)
    Kokkos::Array<double, 2> size;           // spatial extent of the interior
    double dx, dy;                           // spatial cell size

    /**
     * @param ncells_interior Number of interior cells (excluding ghost cells) in each dimension
     * @param ngc Number of ghost cells on each side
     * @param origin Spatial origin {x_min, y_min}
     * @param size Spatial size {Lx, Ly}
     */
    Grid(const Kokkos::Array<int, DIM> ncells_interior, int ngc, const Kokkos::Array<double, 2> origin,
         const Kokkos::Array<double, 2> size)
        : ngc(ngc),
          ncells_interior(ncells_interior),
          origin(origin),
          size(size) {
        for (int d = 0; d < DIM; ++d)
            ncells[d] = ncells_interior[d] + 2 * ngc;
        dx = size[0] / ncells_interior[0];
        dy = size[1] / ncells_interior[1];
    }

    /// Spatial cell size {dx, dy}
    KOKKOS_INLINE_FUNCTION
    Kokkos::Array<double, 2> spacing() const { return {dx, dy}; }

    /// Spatial center of cell (i, j): returns {x, y}
    KOKKOS_INLINE_FUNCTION
    Kokkos::Array<double, 2> center(int i, int j) const {
        return {
            origin[0] + (i - ngc) * dx + dx / 2.0,
            origin[1] + (j - ngc) * dy + dy / 2.0,
        };
    }

    /// Phase-space cell size for species p: returns {dx, dy, dvx, dvy}
    KOKKOS_INLINE_FUNCTION
    Kokkos::Array<double, DIM> spacing(const SpeciesParams& p) const { return {dx, dy, p.dvx, p.dvy}; }

    /// Phase-space center of cell (i, j, iv, jv) for species p: returns {x, y, vx, vy}
    KOKKOS_INLINE_FUNCTION
    Kokkos::Array<double, DIM> center(int i, int j, int iv, int jv, const SpeciesParams& p) const {
        return {
            origin[0] + (i - ngc) * dx + dx / 2.0,
            origin[1] + (j - ngc) * dy + dy / 2.0,
            p.vx(iv, ngc),
            p.vy(jv, ngc),
        };
    }
};
