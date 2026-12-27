"""Python configuration and lifetime management for native simulations."""

from contextlib import contextmanager
from dataclasses import dataclass
import gc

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
        self._sim = _core.Simulation(grid, len(self.species), models[electrons.lower()])
        for i, s in enumerate(self.species):
            self._sim.set_species(i, s.name, s.m, s.q, s.T, s.v_origin, s.v_size)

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
