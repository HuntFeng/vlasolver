"""Built-in particle and potential boundary conditions."""

from dataclasses import dataclass
from inspect import signature

import numpy as np

from . import _core
from ._core import (
    AbsorbingWall,
    ElectronInflowScale,
    PrescribedInflow,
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


def Potential(
    *,
    x=None,
    y=None,
    x_low=None,
    x_high=None,
    y_low=None,
    y_high=None,
    object_value=None,
    object_on_y_low=False,
):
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


@dataclass(frozen=True)
class Dirichlet:
    value: object = 0.0


@dataclass(frozen=True)
class Neumann:
    """d(phi)/dx or d(phi)/dy in potential per length, positive axis on both faces."""

    gradient: float = 0.0


@dataclass(frozen=True)
class Symmetric:
    """Even reflection about the domain edge."""


@dataclass(frozen=True)
class Periodic:
    """Wrap both faces of one axis."""

    def __new__(cls, axis=None):
        # Compatibility with sim.add(bc.Periodic(axis=...)).
        if axis is not None:
            return _core.Periodic(axis)
        return super().__new__(cls)


@dataclass(frozen=True)
class Injecting:
    profile: object


@dataclass(frozen=True)
class Open:
    """Extend the adjacent cell's distribution into the ghost slab."""


@dataclass(frozen=True)
class Absorbing:
    """Zero incoming particles and extrapolate outflow."""


@dataclass(frozen=True)
class Reflecting:
    """Mirror position and reverse normal velocity."""


@dataclass(frozen=True)
class UniformCharge:
    sigma0: float = 0.0


@dataclass(frozen=True)
class LocalCharge:
    sigma0: float = 0.0


@dataclass(frozen=True)
class Dielectric:
    permittivity: float
    surface_charge: UniformCharge | LocalCharge

    def __post_init__(self):
        if not np.isfinite(self.permittivity) or self.permittivity <= 0:
            raise ValueError("Expected positive finite permittivity")
        if not isinstance(self.surface_charge, (UniformCharge, LocalCharge)):
            raise ValueError("Expected UniformCharge or LocalCharge")


@dataclass(frozen=True, eq=False)
class ImmersedObject:
    geometry: object
    potential_bc: Dirichlet | Dielectric
    particle_bc: object

    def __post_init__(self):
        if not isinstance(self.potential_bc, (Dirichlet, Dielectric)):
            raise ValueError("Expected Dirichlet or Dielectric for an immersed object")
        conditions = self.particle_bc
        for c in conditions.values() if isinstance(conditions, dict) else [conditions]:
            if not isinstance(c, Absorbing) and c != "absorbing":
                raise ValueError("Only absorbing immersed surfaces are supported")


_FACES = ("x_low", "x_high", "y_low", "y_high")
_FIELD = (Dirichlet, Neumann, Symmetric, Periodic)
_PARTICLE = (Injecting, Open, Absorbing, Reflecting, Periodic)


def _faces(specs, allowed):
    if specs is None:
        return None
    if not isinstance(specs, dict):
        raise ValueError("boundary_conditions must be a dictionary")
    names = {c.__name__.lower(): c for c in allowed if c is not Injecting}
    result = {}
    for key, condition in specs.items():
        if key not in (*_FACES, "x", "y"):
            raise ValueError(f"Unknown boundary face {key!r}")
        if isinstance(condition, str) and condition in names:
            condition = names[condition]()
        if not isinstance(condition, allowed):
            raise ValueError(f"Invalid condition for {key}: {condition!r}")
        for face in _FACES:
            if face.startswith(key):
                if face in result:
                    raise ValueError(f"Overlapping specifications for {face}")
                result[face] = condition
    for axis in ("x", "y"):
        if isinstance(result.get(axis + "_low"), Periodic) != isinstance(
            result.get(axis + "_high"), Periodic
        ):
            raise ValueError("Periodic faces must be paired")
    default = Neumann() if allowed is _FIELD else Open()
    return {face: result.get(face, default) for face in _FACES}


def _slabs(g):
    return (np.s_[:g, :], np.s_[-g:, :], np.s_[:, :g], np.s_[:, -g:])


def _particles(sim, index, species):
    grid = sim.grid
    g = grid.ngc
    x, y = np.broadcast_arrays(*grid.centers())
    vx, vy = grid.velocity_centers(species)
    kinds, profiles = [], []
    for k, slab in enumerate(_slabs(g)):
        cond = species.boundary_conditions[_FACES[k]]
        kinds.append(type(cond).__name__.lower())
        if isinstance(cond, Reflecting):
            axis = k // 2
            if not np.isclose(
                species.velocity.origin[axis],
                -species.velocity.size[axis] / 2,
                atol=0.0,
            ):
                raise ValueError("Reflection requires symmetric normal velocities")
        if not isinstance(cond, Injecting):
            profiles.append(None)
            continue
        data = cond.profile
        if callable(data):
            data = data(x[slab][..., None, None], y[slab][..., None, None], vx, vy)
        elif not isinstance(data, np.ndarray):
            raise ValueError("Injection requires an array or callable")
        data = np.asarray(data)
        if data.shape[:2] == grid.shape and data.ndim == 4:
            data = data[slab]
        if data.shape[-2:] == sim.distribution_shape[2:]:
            data = data[..., g:-g, g:-g]
        shape = (*x[slab].shape, *species.velocity.n)
        profiles.append(np.ascontiguousarray(np.broadcast_to(data, shape), dtype=float))
    sim._set_faces(index, kinds, profiles)


def _surface_area(grid, eta):
    """Project cut Cartesian edges onto the tangent, per solid cell."""
    g = grid.ngc
    inside = np.zeros_like(eta, dtype=bool)
    inside[g:-g, g:-g] = True
    plasma = inside & (eta > 0)
    solid = inside & (eta <= 0)
    gx, gy = np.gradient(eta, grid.dx, grid.dy)
    norm = np.hypot(gx, gy)
    area = np.zeros_like(eta)
    exposed = np.zeros_like(eta)
    for axis, grad, length in [(0, gx, grid.dy), (1, gy, grid.dx)]:
        projection = np.divide(abs(grad), norm, out=np.ones_like(norm), where=norm > 0)
        for direction in (-1, 1):
            cut = solid & np.roll(plasma, direction, axis)
            area[cut] += length * projection[cut]
            exposed[cut] += length
    # At unresolved tips a centred gradient can be tangent to every cut.
    # Retain the Cartesian face area there so no deposited charge is lost.
    return np.where(area > 0, area, exposed)


def _objects(sim, x, y):
    fields = []
    names = {p.name for p in sim.species}
    for obj in sim.objects:
        if isinstance(obj.particle_bc, dict) and obj.particle_bc.keys() != names:
            raise ValueError(
                "Immersed particle conditions must cover exactly the species names"
            )
        eta = obj.geometry(x, y) if callable(obj.geometry) else obj.geometry
        fields.append(np.broadcast_to(np.asarray(eta, dtype=float), x.shape))
    if np.any(np.sum(np.asarray(fields) <= 0, axis=0) > 1):
        raise ValueError("Immersed objects must not overlap")
    owner = np.argmin(fields, axis=0)
    eta = np.min(fields, axis=0)
    if not np.isfinite(eta).all():
        raise ValueError("Level sets must be finite")
    # Assign cut edges to the solid they actually intersect, even for
    # level sets with different scales.
    area = _surface_area(sim.grid, eta)
    for axis in (0, 1):
        for direction in (-1, 1):
            adjacent = np.roll(area > 0, direction, axis) & (eta > 0)
            owner[adjacent] = np.roll(owner, direction, axis)[adjacent]
    sim._owners(owner.astype(float))
    # The transport and Poisson stencils require a strict sign at cell centers.
    eta[eta == 0] = -np.finfo(float).eps * max(np.max(abs(eta)), np.finfo(float).tiny)
    sim.set_surface(eta)
    minus = sim.get_eps_m()
    for index, obj in enumerate(sim.objects):
        condition = obj.potential_bc
        if isinstance(condition, Dielectric):
            mask = owner == index
            minus[mask] = condition.permittivity
            model = condition.surface_charge
            weights = np.where(mask, area, 0.0)
            sim._dielectric(
                index, weights, model.sigma0, isinstance(model, UniformCharge)
            )
            sim._charge[obj] = (f"sigma_{index}", weights)
    sim.set_permittivity(sim.get_eps_p(), minus)
    return owner, eta


class _PotentialMap:
    def __init__(self, sim):
        grid = sim.grid
        x, y = np.broadcast_arrays(*grid.centers())
        self.kinds = np.full(x.shape, _core._interior, dtype=float)
        self.values = np.zeros(x.shape)
        self.dynamic = []
        g = grid.ngc
        faces = grid.boundary_conditions or _faces({}, _FIELD)
        # Assign each point once, so a time-dependent face can never
        # overwrite a static corner or a fixed wall when refreshed.
        slabs = _slabs(g)
        labels = np.full(x.shape, -1)
        for k in (2, 3, 0, 1):
            labels[slabs[k]] = k
        for k in (2, 3):
            if isinstance(faces[_FACES[k]], Dirichlet):
                for m in (0, 1):
                    if isinstance(faces[_FACES[m]], Symmetric):
                        labels[slabs[m][0], slabs[k][1]] = k
        if sim.objects:
            owner, eta = _objects(sim, x, y)
            for index, obj in enumerate(sim.objects):
                if isinstance(obj.potential_bc, Dirichlet):
                    # Extend fixed surfaces through y_low, excluding x corners.
                    mask = (
                        (owner == index)
                        & (eta < 0.0)
                        & ((labels == -1) | (labels == 2))
                    )
                    labels[mask] = -2
                    self.kinds[mask] = _core.Boundary.dirichlet.value
                    self._profile(obj.potential_bc.value, x, y, mask, slice(None))
        for k, face in enumerate(_FACES):
            cond = faces[face]
            mask = labels == k
            self.kinds[mask] = _core.Boundary[type(cond).__name__.lower()].value
            if isinstance(cond, Dirichlet):
                self._profile(cond.value, x, y, slabs[k], mask[slabs[k]])
            elif isinstance(cond, Neumann):
                self.values[mask] = cond.gradient

    def _profile(self, value, x, y, region, active):
        def assign(data):
            if np.shape(data) == x.shape:
                data = np.asarray(data)[region]
            dest = self.values[region]
            if np.ndim(data) == 1 and dest.ndim == 2 and region[0] == slice(None):
                data = np.asarray(data)[:, None]
            dest[active] = np.broadcast_to(data, dest.shape)[active]
            self.values[region] = dest

        if callable(value):
            try:
                signature(value).bind(x, y, 0.0)
            except TypeError, ValueError:
                value = value(x[region], y[region])
            else:
                self.dynamic.append(
                    lambda time: assign(value(x[region], y[region], time))
                )
                return
        assign(value)

    def refresh(self, sim, time):
        for update in self.dynamic:
            update(time)
        sim._potential_map(self.kinds, self.values)
