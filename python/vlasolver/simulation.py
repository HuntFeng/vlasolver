"""Python configuration and lifetime management for native simulations."""

from contextlib import contextmanager
from dataclasses import dataclass
import gc
from operator import index

from . import _core


@contextmanager
def session():
    """Run any number of simulations in one Kokkos session per process."""
    _core.initialize()
    try:
        yield
    finally:
        gc.collect()
        _core.finalize()


@dataclass(frozen=True)
class Species:
    """Kinetic species with a velocity grid specified by lower edges and extents."""

    name: str
    m: float
    q: float
    T: float
    v_origin: tuple[float, float]
    v_size: tuple[float, float]


class Simulation:
    """One shared grid and one distribution per kinetic species.

    Arrays include all ghost layers. Use grid.shape[:2] for spatial fields
    and grid.shape for each (x, y, vx, vy) distribution. Getters return
    independent C-order NumPy arrays. Species indices start at zero.
    """

    def __init__(self, grid, species, electrons="kinetic"):
        models = {
            "kinetic": _core.ElectronModel.Kinetic,
            "boltzmann": _core.ElectronModel.Boltzmann,
        }
        if electrons.lower() not in models:
            raise ValueError("electrons must be 'kinetic' or 'boltzmann'")
        self.grid = grid
        self.species = tuple(species)
        self._diagnostics = []
        self._sim = _core.Simulation(grid, len(self.species), models[electrons.lower()])
        for i, s in enumerate(self.species):
            self._sim.set_species(i, s.name, s.m, s.q, s.T, s.v_origin, s.v_size)

    def add_diagnostic(self, callback, *, period, initial=False, final=False):
        """Call callback(self) at absolute multiples of period.

        Register before initialize() for initial output. Set final=True to
        also observe the end of a nonempty run with finalize_output=True.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        if type(period) is not int or period <= 0:
            raise ValueError("period must be a positive integer")
        self._diagnostics.append((callback, period, initial, final))

    def _dispatch(self, due):
        if due:
            self._sim.compute_diagnostics()
            for callback in due:
                callback(self)

    def initialize(self):
        self._sim.initialize()
        self._dispatch([cb for cb, _, initial, _ in self._diagnostics if initial])

    def run(self, nsteps, *, finalize_output=False):
        """Advance in native batches, stopping for diagnostics in registration order."""
        nsteps = index(nsteps)
        if nsteps < 0:
            raise ValueError("nsteps must be nonnegative")
        start = self.step_index
        stop = start + nsteps
        while start < stop:
            end = stop
            for _, period, _, _ in self._diagnostics:
                end = min(end, start + period - start % period)
            self._sim.advance(end - start)
            at_final = finalize_output and end == stop
            self._dispatch([
                cb for cb, period, _, final in self._diagnostics
                if end % period == 0 or (at_final and final)
            ])
            start = end

    def step(self):
        self.run(1)

    def advance(self, nsteps):
        self.run(nsteps)

    @property
    def dt(self):
        return self._sim.dt

    @dt.setter
    def dt(self, value):
        self._sim.dt = value

    @property
    def step_index(self):
        return self._sim.step_index

    @property
    def time(self):
        return self._sim.time

    def __getattr__(self, name):
        return getattr(self._sim, name)
