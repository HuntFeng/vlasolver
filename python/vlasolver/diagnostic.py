"""Scheduled file diagnostics and simulation field selection."""

from dataclasses import asdict, is_dataclass

import numpy as np

from .io import HDF5Writer

_WRITERS = {"h5": HDF5Writer}


def _validate_period(period):
    if type(period) is not int or period <= 0:
        raise ValueError("period must be a positive integer")


class Diagnostic:
    """Write initial and final snapshots plus absolute multiples of period.

    Every derived callback receives the simulation and returns a spatial array
    including ghosts. attrs accepts a mapping or dataclass of extra metadata.
    """

    def __init__(self, fields=None, period=None, *, derived=None, path="./",
                 prefix="output", async_write=True, format="h5", attrs=None):
        if period is not None:
            _validate_period(period)
        if isinstance(fields, str):
            raise TypeError("fields must be a sequence of field names")
        self.fields = tuple(dict.fromkeys(fields or ()))
        self.derived = dict(derived or {})
        if not (self.fields or self.derived):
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
        grid = sim.grid
        nx, ny, nvx, nvy = grid.n
        attrs = dict(self.attrs, step=sim.step_index, time=sim.time, dt=sim.dt,
                     n=grid.n, nx=nx, ny=ny, nvx=nvx, nvy=nvy, ngc=grid.ngc,
                     origin=grid.origin, size=grid.size)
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
            if not isinstance(field, np.ndarray) or field.shape != grid.shape[:2]:
                raise ValueError(f"{name} must be a spatial NumPy array including ghost cells")
            arrays[name] = field.copy()

        # Release each distribution before requesting another native copy.
        first = True
        for name in requested_f[:-1]:
            self.writer._write_batch(sim.step_index, {name: sim.get_f(distributions[name])},
                                     attrs=attrs, first=first, last=False)
            first = False
        if requested_f:
            name = requested_f[-1]
            arrays[name] = sim.get_f(distributions[name])
        self.writer._write_batch(sim.step_index, arrays, attrs=attrs, first=first, last=True)
