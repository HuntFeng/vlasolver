"""Built-in particle and potential boundary conditions."""

from . import _core
from ._core import (
    AbsorbingWall,
    ElectronInflowScale,
    Periodic,
    PrescribedInflow,
    QuarterDomain,
    ReflectingY,
    ZeroInflow,
)


def _boundary(spec):
    kind, value = (spec, 0.0) if isinstance(spec, str) else spec
    try:
        boundary = _core.Boundary[kind.lower()]
    except KeyError:
        raise ValueError(f"Unknown potential boundary {kind!r}") from None
    return _core.BoundaryValue(boundary, value)


def Potential(*, x=None, y=None, x_low=None, x_high=None, y_low=None, y_high=None,
              object_value=None, object_on_y_low=False):
    """Set both faces of an axis or individual faces, defaulting to zero Neumann.

    Each specification is a kind or (kind, value) pair. Supported kinds are
    periodic, symmetric, dirichlet and neumann. Supply object_value to fix
    the immersed object's potential. Set object_on_y_low to extend that
    potential through the bottom ghost rows inside the object.
    """
    def faces(axis, low, high):
        if axis is not None:
            if low is not None or high is not None:
                raise ValueError("Choose either an axis or its individual faces")
            low = high = axis
        return tuple(_boundary("neumann" if f is None else f) for f in (low, high))

    return _core.PotentialBC(
        *faces(x, x_low, x_high),
        *faces(y, y_low, y_high),
        object_value is not None,
        0.0 if object_value is None else object_value,
        object_on_y_low,
    )
