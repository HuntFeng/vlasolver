#include "grid.hpp"

Grid::Grid(const Kokkos::Array<int, DIM> ncells_interior, int ngc, const Kokkos::Array<double, 2> origin,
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
