"""Scheduled file diagnostics and simulation field selection."""

from dataclasses import asdict, is_dataclass

import json
import numpy as np

from .io import HDF5Writer, SnapshotWriter

_WRITERS = {"h5": HDF5Writer, "hdf": SnapshotWriter}


def _validate_period(period):
    if type(period) is not int or period <= 0:
        raise ValueError("period must be a positive integer")


class Diagnostic:
    """Write initial and final snapshots plus absolute multiples of period.

    Every derived callback receives the simulation and returns a spatial array
    including ghosts. attrs accepts a mapping or dataclass of extra metadata.
    """

    def __init__(
        self,
        fields=None,
        period=None,
        *,
        derived=None,
        path="./",
        prefix="output",
        async_write=True,
        format="hdf",
        attrs=None,
        include_f=False,
    ):
        if period is not None:
            _validate_period(period)
        if isinstance(fields, str):
            raise TypeError("fields must be a sequence of field names")
        self.fields = tuple(dict.fromkeys(fields or ()))
        self.derived = dict(derived or {})
        self.include_f = include_f
        if not (self.fields or self.derived or include_f):
            raise ValueError("Specify fields or derived quantities")
        if not all(callable(func) for func in self.derived.values()):
            raise TypeError("Derived fields must be callable")
        if format not in _WRITERS:
            raise ValueError(f"Unknown diagnostic format {format!r}")
        self.period = period
        self.attrs = asdict(attrs) if is_dataclass(attrs) else dict(attrs or {})
        self.writer = _WRITERS[format](path, prefix, async_write)

    def __call__(self, sim):
        self.writer.flush()
        if isinstance(self.writer, SnapshotWriter):
            return self._snapshot(sim)
        if self.include_f:
            raise ValueError(
                "Legacy h5 diagnostics require a uniform grid and explicit fields"
            )
        grid = sim.grid
        counts = grid.n + sim.species[0].velocity.n
        nx, ny, nvx, nvy = counts
        attrs = dict(
            self.attrs,
            step=sim.step_index,
            time=sim.time,
            dt=sim.dt,
            n=counts,
            nx=nx,
            ny=ny,
            nvx=nvx,
            nvy=nvy,
            ngc=grid.ngc,
            origin=grid.origin,
            size=grid.size,
        )
        densities = {"n" + s.name: i for i, s in enumerate(sim.species)}
        for short, long in [("ne", "electron"), ("ni", "ion")]:
            if "n" + long in densities:
                densities.setdefault(short, densities["n" + long])
        distributions = {"f" + s.name: i for i, s in enumerate(sim.species)}
        arrays = {}
        requested_f = []
        for name in self.fields:
            if name in self.derived:
                continue
            if name == "sigma" and sim._charge:
                for dataset, _ in sim._charge.values():
                    arrays[dataset] = sim.get_diagnostic(dataset)
            elif name in distributions:
                requested_f.append(name)
            elif name in densities:
                arrays[name] = sim.get_n(densities[name])
            elif name in ("phi", "Ex", "Ey", "eta", "rho", "eps_p", "eps_m"):
                arrays[name] = getattr(sim, "get_" + name)()
            else:
                arrays[name] = sim.get_diagnostic(name)
        for name, func in self.derived.items():
            field = func(sim)
            if not isinstance(field, np.ndarray) or field.shape != grid.shape:
                raise ValueError(
                    f"{name} must be a spatial NumPy array including ghost cells"
                )
            arrays[name] = field.copy()

        # Release each distribution before requesting another native copy.
        first = True
        for name in requested_f[:-1]:
            self.writer._write_batch(
                sim.step_index,
                {name: sim.get_f(distributions[name])},
                attrs=attrs,
                first=first,
                last=False,
            )
            first = False
        if requested_f:
            name = requested_f[-1]
            arrays[name] = sim.get_f(distributions[name])
        self.writer._write_batch(
            sim.step_index, arrays, attrs=attrs, first=first, last=True
        )

    def _snapshot(self, sim):
        from .bc import _surface_area

        grid = sim.grid
        g = grid.ngc

        def active(values):
            values = np.asarray(values)
            if values.shape[:2] != grid.shape:
                raise ValueError("Expected a spatial array including ghosts")
            return values[g:-g, g:-g].reshape((-1, *values.shape[2:]))

        names = [sp.name for sp in sim.species]
        if len(set(names)) != len(names):
            raise ValueError("Snapshot species names must be unique")
        species = [
            dict(
                name=s.name,
                m=s.m,
                q=s.q,
                T=s.T,
                origin=s.velocity.origin,
                size=s.velocity.size,
                n=s.velocity.n,
            )
            for s in sim.species
        ]
        densities = {"n" + name: i for i, name in enumerate(names)}
        for short, long in (("ne", "electron"), ("ni", "ion")):
            if long in names:
                densities.setdefault(short, names.index(long))
        distributions = {
            prefix + name: i for i, name in enumerate(names) for prefix in ("f", "f_")
        }
        eta = sim.get_eta()
        solid = active(eta <= 0)
        arrays = dict(solid=solid.astype(np.uint8))
        if solid.any():
            arrays["surface"] = active(_surface_area(grid, eta))
        wanted = set(range(len(names))) if self.include_f is True else set()
        if self.include_f and self.include_f is not True:
            for item in self.include_f:
                wanted.add(names.index(item) if isinstance(item, str) else item)
        for key in self.fields:
            if key in self.derived or key in arrays:
                continue
            if key == "f":
                wanted.update(range(len(names)))
            elif key in distributions:
                wanted.add(distributions[key])
            elif key == "n":
                values = [active(sim.get_n(i)) for i in range(len(names))]
                arrays[key] = values[0] if len(names) == 1 else np.column_stack(values)
            elif key in densities:
                arrays[key] = active(sim.get_n(densities[key]))
            elif key == "sigma":
                if not sim._charge:
                    raise ValueError("No recorded surface charge")
                for dataset, _ in sim._charge.values():
                    arrays[dataset] = active(sim.get_diagnostic(dataset))
            elif key in (
                "E",
                "Ex",
                "Ey",
                "phi",
                "rho",
                "eta",
                "eps_p",
                "eps_m",
                "surface",
            ):
                getter = getattr(sim, "get_" + key, None)
                if getter is None:
                    raise ValueError(f"Field {key} unavailable on this layout")
                arrays[key] = active(getter())
            else:
                arrays[key] = active(sim.get_diagnostic(key))
        for key, func in self.derived.items():
            if key in arrays or key == "E" or key in distributions:
                raise ValueError(f"Reserved snapshot field {key}")
            arrays[key] = active(func(sim)).copy()
        for i in sorted(wanted):
            values = sim.get_f(i)
            values = values[:, :, g:-g, g:-g]
            arrays["f_" + names[i]] = active(values)
        field_time = sim.time - (sim.dt / 2 if sim.step_index else 0)
        attrs = dict(
            self.attrs,
            version=1,
            step=sim.step_index,
            time=sim.time,
            dt=sim.dt,
            field_time=field_time,
            origin=grid.origin,
            size=grid.size,
            base_n=grid.n,
            species=json.dumps(species),
            electrons=sim.electrons,
            density_species=json.dumps(
                {k: names[i] for k, i in densities.items() if k in arrays}
            ),
        )
        self.writer._write_batch(
            sim.step_index, arrays, attrs=attrs, first=True, last=True
        )
