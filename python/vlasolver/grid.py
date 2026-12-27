"""Sparse cell coordinates in simulation array order."""

import numpy as np

from . import _core, bc


def _centers(counts, origin, size, padding):
    def axis(n, start, extent):
        spacing = extent / n
        return start + np.arange(-padding, n + padding) * spacing + spacing / 2

    x, y = (axis(*args) for args in zip(counts, origin, size, strict=True))
    return x[:, None], y[None, :]


class Grid(_core.Grid):
    """Shared phase-space grid. center(i, j) uses indices including ghosts."""

    def __new__(cls, n=None, ngc=3, origin=None, size=None, *, number_of_cells=None,
                lower_bound=None, upper_bound=None, boundary_conditions=None):
        if number_of_cells is not None:
            if n is not None:
                raise ValueError("Choose n or number_of_cells")
            n = tuple(number_of_cells)
            if len(n) == 2:
                n += (1, 1)
        if lower_bound is not None or upper_bound is not None:
            if origin is not None or size is not None or lower_bound is None or upper_bound is None:
                raise ValueError("Specify origin and size or lower_bound and upper_bound")
            origin = lower_bound
            size = tuple(b-a for a, b in zip(lower_bound, upper_bound, strict=True))
        grid = super().__new__(cls, n, ngc, origin, size)
        grid.boundary_conditions = bc._faces(boundary_conditions, bc._FIELD)
        return grid

    def __init__(self, *args, **kwargs):
        # The native grid is constructed by __new__.
        pass

    def centers(self, ghosts=True):
        """Return spatial cell centers as a column and a row."""
        return _centers(self.n[:2], self.origin, self.size, self.ngc if ghosts else 0)

    def velocity_centers(self, species, ghosts=False):
        """Return velocity centers for one species, interior cells by default."""
        return _centers(self.n[2:], species.v_origin, species.v_size, self.ngc if ghosts else 0)
