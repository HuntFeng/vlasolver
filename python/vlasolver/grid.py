"""Sparse cell coordinates in simulation array order."""

import numpy as np

from . import _core


def _centers(counts, origin, size, padding):
    def axis(n, start, extent):
        spacing = extent / n
        return start + np.arange(-padding, n + padding) * spacing + spacing / 2

    x, y = (axis(*args) for args in zip(counts, origin, size, strict=True))
    return x[:, None], y[None, :]


class Grid(_core.Grid):
    """Shared phase-space grid. center(i, j) uses indices including ghosts."""

    def centers(self, ghosts=True):
        """Return spatial cell centers as a column and a row."""
        return _centers(self.n[:2], self.origin, self.size, self.ngc if ghosts else 0)

    def velocity_centers(self, species, ghosts=False):
        """Return velocity centers for one species, interior cells by default."""
        return _centers(self.n[2:], species.v_origin, species.v_size, self.ngc if ghosts else 0)
