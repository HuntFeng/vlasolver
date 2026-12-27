"""Python configuration and lifetime management for native simulations."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import gc
from operator import index

from . import _core
from .diagnostic import Diagnostic, _validate_period


_session_writers = None


@contextmanager
def session():
    """Run any number of simulations in one Kokkos session per process."""
    global _session_writers
    _core.initialize()
    try:
        with ExitStack() as _session_writers:
            yield
    finally:
        _session_writers = None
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

    def add_diagnostic(self, callback, *, period=None, initial=False, final=False):
        """Call callback(self) at absolute multiples of period.

        Register before initialize() for initial output. Set final=True to
        also observe the end of a nonempty run with finalize_output=True.
        """
        if isinstance(callback, Diagnostic):
            if period is not None or initial or final:
                raise ValueError("Set the period on Diagnostic, which includes initial and final output")
            if _session_writers is None:
                raise RuntimeError("Register file diagnostics inside vlasolver.session()")
            _session_writers.callback(callback.writer.close)
            period = callback.period
            initial = final = True
        elif not callable(callback):
            raise TypeError("callback must be callable")
        else:
            _validate_period(period)
        self._diagnostics.append((callback, period, initial, final))

    def _dispatch(self, due):
        if due:
            self._sim.compute_diagnostics()
            for callback in due:
                callback(self)

    def initialize(self):
        self._sim.initialize()
        self._dispatch([cb for cb, _, initial, _ in self._diagnostics if initial])

    def run(self, nsteps, *, finalize_output=True):
        """Advance in native batches, stopping for diagnostics in registration order."""
        nsteps = index(nsteps)
        if nsteps < 0:
            raise ValueError("nsteps must be nonnegative")
        start = self.step_index
        stop = start + nsteps
        while start < stop:
            end = stop
            for _, period, _, _ in self._diagnostics:
                if period is not None:
                    end = min(end, start + period - start % period)
            self._sim.advance(end - start)
            at_final = finalize_output and end == stop
            self._dispatch([
                cb for cb, period, _, final in self._diagnostics
                if (period is not None and end % period == 0) or (at_final and final)
            ])
            start = end
        if nsteps and finalize_output:
            for callback, *_ in self._diagnostics:
                if isinstance(callback, Diagnostic):
                    callback.writer.flush()

    def step(self):
        self.run(1, finalize_output=False)

    def advance(self, nsteps):
        self.run(nsteps, finalize_output=False)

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
