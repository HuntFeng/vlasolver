"""Spatial and velocity grids in simulation array order."""

from dataclasses import dataclass
from math import floor, isfinite
from numbers import Integral, Real

import numpy as np

from . import _core, bc


def _pair(values, name):
    try:
        pair = tuple(values)
    except TypeError:
        pair = ()
    if len(pair) != 2 or any(
        isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in pair
    ):
        raise ValueError(f"{name} must contain two finite numbers")
    return pair


def _resolve(n, widths, origin, size, lower, upper):
    if lower is not None or upper is not None:
        if origin is not None or size is not None or lower is None or upper is None:
            raise ValueError("Specify origin and size or lower and upper")
        origin = _pair(lower, "lower")
        size = tuple(float(b) - float(a) for a, b in zip(origin, _pair(upper, "upper")))
    origin = tuple(map(float, _pair(origin, "origin")))
    size = tuple(map(float, _pair(size, "size")))
    if any(
        length <= 0 or not isfinite(x + length) or x + length <= x
        for x, length in zip(origin, size)
    ):
        raise ValueError("Each axis must have finite increasing bounds")
    if (n is None) == (widths is None):
        raise ValueError("Specify exactly one of n or widths")
    if widths is not None:
        widths = _pair(widths, "widths")
        if any(
            w <= 0 or not isfinite(length / float(w)) for length, w in zip(size, widths)
        ):
            raise ValueError("widths must be positive and yield finite counts")
        n = tuple(
            max(1, floor(length / float(w) + 0.5)) for length, w in zip(size, widths)
        )
    n = _pair(n, "n")
    if any(not isinstance(i, Integral) or not 1 <= i <= 2**31 - 1 for i in n):
        raise ValueError("n must contain two positive 32-bit integers")
    return tuple(map(int, n)), origin, size


def _centers(counts, origin, widths, padding):
    x, y = (
        start + np.arange(-padding, n + padding) * h + h / 2
        for n, start, h in zip(counts, origin, widths)
    )
    return x[:, None], y[None, :]


@dataclass(frozen=True, init=False)
class VelocityGrid:
    """Velocity bins specified by counts or approximate widths at fixed bounds."""

    n: tuple[int, int]
    origin: tuple[float, float]
    size: tuple[float, float]

    def __init__(
        self, n=None, *, lower=None, upper=None, origin=None, size=None, widths=None
    ):
        n, origin, size = _resolve(n, widths, origin, size, lower, upper)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "size", size)

    @property
    def lower(self):
        return self.origin

    @property
    def upper(self):
        return tuple(x + length for x, length in zip(self.origin, self.size))

    @property
    def widths(self):
        return tuple(length / n for length, n in zip(self.size, self.n))

    @property
    def edges(self):
        """One 1D array of bin edges per axis."""
        return tuple(
            np.linspace(x, x + length, n + 1)
            for x, length, n in zip(self.origin, self.size, self.n)
        )

    def centers(self, padding=0):
        """Return bin centers as a column and a row for broadcasting."""
        return _centers(self.n, self.origin, self.widths, padding)


class Grid(_core.Grid):
    """Base spatial grid. Requested widths round to nearest counts, ties up."""

    def __new__(
        cls,
        n=None,
        ngc=3,
        origin=None,
        size=None,
        *,
        lower=None,
        upper=None,
        widths=None,
        boundary_conditions=None,
    ):
        n, origin, size = _resolve(n, widths, origin, size, lower, upper)
        # Standalone spatial solvers accept a native Grid with unused velocity axes.
        grid = super().__new__(cls, (*n, 1, 1), ngc, origin, size)
        grid.boundary_conditions = bc._faces(boundary_conditions, bc._FIELD)
        return grid

    def __init__(self, *args, **kwargs):
        # The native grid is constructed by __new__.
        pass

    @property
    def n(self):
        return super().n[:2]

    @property
    def shape(self):
        return super().shape[:2]

    @property
    def widths(self):
        return self.dx, self.dy

    def centers(self, ghosts=True):
        """Return spatial cell centers as a column and a row."""
        return _centers(self.n, self.origin, self.widths, self.ngc if ghosts else 0)

    def velocity_centers(self, species, ghosts=False):
        return species.velocity.centers(self.ngc if ghosts else 0)

    def _phase_grid(self, species):
        if not species:
            raise ValueError("At least one species is required")
        counts = species[0].velocity.n
        for sp in species[1:]:
            if sp.velocity.n != counts:
                raise ValueError(
                    "Both uniform and AMR solvers require shared velocity counts "
                    f"across species, got {counts} and {sp.velocity.n} for {sp.name}"
                )
        return _core.Grid(self.n + counts, self.ngc, self.origin, self.size)
