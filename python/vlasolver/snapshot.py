"""Lazy, step-local views of uniform solver snapshots. No plotting dependencies."""

from dataclasses import dataclass
from functools import cached_property
from numbers import Integral
import json
from pathlib import Path

import numpy as np

from .grid import VelocityGrid
from .io import uniform_keys


class Mesh:
    """Active uniform cells in solver order."""

    def __init__(self, keys, origin, size, n, solid):
        self.keys = np.asarray(keys, dtype=np.int64)
        self.origin = tuple(origin)
        self.size = tuple(size)
        self.n = tuple(map(int, n))
        self.solid = None if solid is None else np.asarray(solid, dtype=bool)
        self.indices = self.keys
        self.widths = np.broadcast_to(np.array(size) / self.n, self.indices.shape)
        self.centers = self.origin + (self.indices + 0.5) * self.widths
        self.areas = np.full(len(self.indices), float(np.prod(np.array(size) / self.n)))
        self.uniform = True

    def plot(self, ax=None, **kwargs):
        from .plot import native_mesh

        return native_mesh(self, ax, **kwargs)

    @property
    def bounds(self):
        lower = self.origin + self.indices * self.widths
        return np.stack((lower, lower + self.widths), axis=1)

    @property
    def vertices(self):
        offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        return (
            self.origin + (self.indices[:, None, :] + offsets) * self.widths[:, None, :]
        )


class Field:
    """Lazy cell-centered data. Accessing values opens only the chosen dataset."""

    centering = "cell"
    units = None

    def __init__(self, snapshot, name, path, *, species=None, components=()):
        self.mesh = snapshot.mesh
        self.name = name
        self.path = snapshot.path
        self.species = species
        self.components = tuple(components)
        self._dataset = path
        self._ghosts = snapshot._ghosts
        self._velocity_n = snapshot._velocity_n

    @cached_property
    def values(self):
        import h5py

        with h5py.File(self.path, "r") as source:
            values = source[self._dataset][...]
        if self._ghosts is not None:
            g = self._ghosts
            shape = tuple(n + 2 * g for n in self.mesh.n)
            if self.name.startswith("f") and values.size != np.prod(shape):
                shape += tuple(n + 2 * g for n in self._velocity_n)
            values = values.reshape(shape + (-1,))
            values = values[(slice(g, -g or None),) * len(shape)]
            values = values.reshape((len(self.mesh.keys), *values.shape[2:]))
            if values.shape[-1] == 1:
                values = values[..., 0]
        if self.name == "E":
            values = values[:, :2]
        if values.shape[0] != len(self.mesh.keys):
            raise ValueError(f"{self.name} does not match the active mesh")
        return values

    def plot(self, ax=None, **kwargs):
        from .plot import native_field

        return native_field(self, ax, **kwargs)

    def to_uniform(self, shape, *, mask_solid=False):
        """Integrate cell values over each output rectangle.

        The result has axes (x, y, ...). Solid cells participate by default.
        With mask_solid=True their contribution is zero, including in partially
        covered pixels. The denominator is always the entire pixel area.
        """
        if (
            not isinstance(shape, (tuple, list, np.ndarray))
            or len(shape) != 2
            or any(
                isinstance(n, bool) or not isinstance(n, Integral) or n < 1
                for n in shape
            )
        ):
            raise ValueError("shape must contain two positive integer counts")
        mesh = self.mesh
        if mask_solid and mesh.solid is None:
            raise ValueError("This file did not record a solid mask")
        values = self.values
        target = np.asarray(shape, dtype=np.int64)
        result = np.zeros(
            (*target, *values.shape[1:]), dtype=np.result_type(values, float)
        )
        # Express endpoints in units of 1/(source count * target count)
        # of the domain. Integer division handles coincident edges exactly.
        counts = np.array(mesh.n)
        for start in range(0, len(values), 16384):
            ids = np.arange(start, min(start + 16384, len(values)))
            if mask_solid:
                ids = ids[~mesh.solid[ids]]
            low = mesh.indices[ids] * target
            high = low + target
            first = low // counts
            span = (high - 1) // counts + 1 - first
            repeats = span.prod(axis=1)
            src = np.repeat(np.arange(len(ids)), repeats)
            offset = np.arange(len(src)) - np.repeat(
                repeats.cumsum() - repeats, repeats
            )
            pixel = first[src] + np.column_stack(divmod(offset, span[src, 1]))
            left = np.maximum(low[src], pixel * counts)
            right = np.minimum(high[src], (pixel + 1) * counts)
            weight = ((right - left) / counts).prod(axis=1)
            weight = weight.reshape((-1,) + (1,) * (values.ndim - 1))
            np.add.at(result, (pixel[:, 0], pixel[:, 1]), values[ids[src]] * weight)
        return result

    @property
    def structured(self):
        return self.values.reshape((*self.mesh.n, *self.values.shape[1:]))


@dataclass(frozen=True)
class SnapshotSpecies:
    name: str
    velocity: VelocityGrid | None
    distribution: Field | None
    m: float | None = None
    q: float | None = None
    T: float | None = None


class Snapshot:
    def __init__(self, path):
        import h5py

        self.path = Path(path)
        self._ghosts = None
        self._velocity_n = None
        self.fields = {}
        self.species = {}
        with h5py.File(path, "r") as source:
            attrs = dict(source.attrs)
            if "VLASolver" in source:
                group = source["VLASolver"]
                attrs.update(group.attrs)
                if attrs["version"] != 1:
                    raise ValueError("Unsupported VLASolver snapshot schema")
                cells = source["VTKHDF/CellData"]
                solid = cells["solid"][:].astype(bool) if "solid" in cells else None
                self.mesh = Mesh(
                    uniform_keys(tuple(int(v) for v in attrs["base_n"])),
                    attrs["origin"],
                    attrs["size"],
                    attrs["base_n"],
                    solid,
                )
                rows = json.loads(attrs["species"])
                for i, row in enumerate(rows):
                    data = group["species"][str(i)]
                    if "f" in data:
                        name = row["name"]
                        self.fields["f_" + name] = Field(
                            self, "f_" + name, data["f"].name, species=name
                        )
            else:
                cells = source["VTKHDF/CellData"]
                if any(key not in attrs for key in ("ngc", "size", "origin", "n")):
                    raise ValueError(
                        "Legacy uniform file lacks domain, counts or ghost metadata"
                    )
                self._ghosts = g = int(attrs["ngc"])
                n = tuple(attrs["n"][:2])
                self._velocity_n = tuple(attrs["n"][2:])
                solid = None
                if "eta" in cells:
                    eta = cells["eta"][:].reshape(tuple(i + 2 * g for i in n))
                    solid = eta[g : -g or None, g : -g or None].ravel() <= 0
                self.mesh = Mesh(
                    uniform_keys(n), attrs["origin"], attrs["size"], n, solid
                )
                rows = []
            names = tuple(row["name"] for row in rows)
            density_species = json.loads(attrs.get("density_species", "{}"))
            for key, dataset in cells.items():
                if key == "solid":
                    continue
                components = ("x", "y") if key == "E" else names if key == "n" else ()
                species = density_species.get(key)
                if key == "n":
                    species = names[0] if len(names) == 1 else names
                elif key.startswith("f_"):
                    species = key[2:]
                self.fields[key] = Field(
                    self, key, dataset.name, species=species, components=components
                )
            for row in rows:
                name = row["name"]
                velocity = None
                if "n" in row:
                    velocity = VelocityGrid(
                        row["n"], origin=row["origin"], size=row["size"]
                    )
                self.species[name] = SnapshotSpecies(
                    name,
                    velocity,
                    self.fields.get("f_" + name),
                    row.get("m"),
                    row.get("q"),
                    row.get("T"),
                )
        self.step = attrs.get("step")
        self.time = attrs.get("time")
        self.field_time = attrs.get("field_time")
        self.surface = {
            key: field
            for key, field in self.fields.items()
            if key in ("surface", "eta", "sigma") or key.startswith("sigma_")
        }
        self.domain = (
            self.mesh.origin,
            tuple(np.add(self.mesh.origin, self.mesh.size)),
        )
        self.metadata = dict(
            attrs,
            domain=self.domain,
            fields=tuple(self.fields),
            species=names,
            field_time=self.field_time,
        )
        self.unavailable = tuple(
            k
            for k, missing in (
                ("step", self.step is None),
                ("time", self.time is None),
                ("field_time", self.field_time is None),
                ("species", not names),
                ("velocity", not rows or "n" not in rows[0]),
                ("solid", self.mesh.solid is None),
            )
            if missing
        )

    def __getitem__(self, name):
        return self.fields[name]


class Run:
    def __init__(self, paths):
        self.paths = tuple(paths)
        if not self.paths:
            raise FileNotFoundError("No solver snapshots found")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [Snapshot(p) for p in self.paths[index]]
        return Snapshot(self.paths[index])


def open_run(path, *, prefix=None):
    """Read a directory, one snapshot, or an explicit ParaView series."""
    import h5py

    path = Path(path)
    if path.is_dir():

        def step(file):
            with h5py.File(file, "r") as source:
                attrs = (
                    source["VLASolver"].attrs if "VLASolver" in source else source.attrs
                )
                return int(attrs.get("step", 0)), file.name

        paths = sorted(
            (
                p
                for p in path.iterdir()
                if p.suffix in (".hdf", ".h5", ".hdf5")
                and (prefix is None or p.name.startswith(prefix + "_"))
            ),
            key=step,
        )
    elif path.suffix == ".series":
        paths = [
            path.parent / row["name"] for row in json.loads(path.read_text())["files"]
        ]
    else:
        paths = [path]
    return Run(paths)
