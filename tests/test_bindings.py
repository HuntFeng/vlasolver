"""End-to-end tests of the installed Python extension, without legacy I/O."""

import subprocess
import sys

import numpy as np
import pytest

import vlasolver as vls
from vlasolver import bc


@pytest.fixture(scope="module", autouse=True)
def runtime():
    with vls.session():
        yield


@pytest.fixture
def grid():
    return vls.Grid(n=(8, 9, 3, 4), ngc=3, origin=(0., 0.), size=(1., 1.))


ion = vls.Species("i", 2., 1., 1., (-3., -2.), (6., 4.))
electron = vls.Species("e", 1., -1., 1., (-1., -1.), (2., 2.))


def test_layout_and_species(grid):
    assert grid.shape == (14, 15, 9, 10)
    sim = vls.Simulation(grid, [ion, electron, ion])
    spatial = grid.shape[:2]
    phi = np.arange(np.prod(spatial), dtype=float).reshape(spatial)
    sim.set_phi(np.asfortranarray(phi))
    sim.set_eps(plus=2., minus=phi + 1)
    sim.set_eta(np.ones(spatial))
    f = np.arange(np.prod(grid.shape), dtype=float).reshape(grid.shape)
    sim.set_f(0, f)
    sim.set_f(1, np.full(grid.shape, 3.))
    f0 = f.copy()
    f.fill(0)
    sim.initialize()

    np.testing.assert_array_equal(sim.get_phi(), phi)
    np.testing.assert_array_equal(sim.get_eps_p(), 2.)
    np.testing.assert_array_equal(sim.get_eps_m(), phi + 1)
    result = sim.get_f(0)
    assert result.flags.c_contiguous and result.dtype == np.float64
    np.testing.assert_array_equal(result, f0)
    result.fill(-1)
    np.testing.assert_array_equal(sim.get_f(0), f0)
    np.testing.assert_array_equal(sim.get_f(2), 0.)
    g = grid.ngc
    density = f0[:, :, g:-g, g:-g].sum(axis=(2, 3)) * 2
    np.testing.assert_allclose(sim.get_n(0), density)
    np.testing.assert_allclose(sim.get_n(1), 12.)
    np.testing.assert_allclose(sim.get_rho(), density - 12.)


def test_hooks_and_steps(grid):
    sim = vls.Simulation(grid, [ion, electron])
    sim.dt = 1e-4
    sim.set_eta(np.ones(grid.shape[:2]))
    g = grid.ngc
    profile = np.ones((grid.shape[0], g, *grid.shape[2:]))
    inflow = bc.PrescribedInflow("y_high", species=0, f=profile)
    inflow.set_scale(2.)
    sim.add(bc.ZeroInflow("y_low"))
    sim.add(bc.AbsorbingWall())
    sim.add(inflow)
    sim.add(bc.ElectronInflowScale("y_high", electron=1, ion=0))
    sim.add(bc.Periodic(axis=0))
    charge = vls.SurfaceCharge(sigma0=-0.25)
    sim.add(charge)
    sim.initialize()
    np.testing.assert_array_equal(sim.get_f(0)[:, -g:, g:-g, g:-g], 2.)
    np.testing.assert_array_equal(sim.get_jump_b(), -charge.value)
    assert sim.step_index == sim.time == 0
    sim.step()
    sim.advance(2)
    sim.compute_diagnostics()
    assert sim.step_index == 3
    assert sim.time == pytest.approx(3 * sim.dt)
    assert sim.diagnostic_names == []
    with pytest.raises(KeyError):
        sim.get_diagnostic("missing")
    with pytest.raises(AttributeError):
        sim.step_index = 4
    with pytest.raises(AttributeError):
        sim.time = 1.


@pytest.mark.parametrize("solver", [vls.Poisson1stOrder, vls.Poisson2ndOrder])
def test_field_solve(grid, solver):
    sim = vls.Simulation(grid, [ion])
    sim.set_eta(np.ones(grid.shape[:2]))
    sim.add(bc.Potential(x=("dirichlet", 1.), y=("dirichlet", 1.)))
    sim.set_poisson_solver(solver(tol=1e-8))
    sim.initialize()
    np.testing.assert_allclose(sim.get_phi(), 1., atol=1e-6)
    field = sim.get_E()
    np.testing.assert_allclose(field, 0., atol=1e-5)
    np.testing.assert_array_equal(sim.get_Ex(), field[:, :, 0])
    np.testing.assert_array_equal(sim.get_Ey(), field[:, :, 1])


def test_inputs(grid):
    with pytest.raises(ValueError):
        vls.Simulation(grid, [])
    sim = vls.Simulation(grid, [ion], electrons="boltzmann")
    with pytest.raises(RuntimeError):
        sim.step()
    with pytest.raises(IndexError):
        sim.get_n(-1)
    with pytest.raises(IndexError):
        sim.set_f(1, np.ones(grid.shape))
    with pytest.raises(ValueError):
        sim.set_eta(np.ones(grid.n[:2]))
    with pytest.raises(ValueError):
        sim.set_f(0, np.ones(grid.shape[:2]))
    sim.set_eta(np.ones(grid.shape[:2]))
    sim.initialize()
    np.testing.assert_array_equal(sim.get_rho(), -1.)


def test_session_cleanup():
    # Exercise finalization with live names in a separate Kokkos process.
    subprocess.run([sys.executable, "-c", """
import numpy as np
import vlasolver as vls
grid = vls.Grid((4, 4, 4, 4), 2, (0, 0), (1, 1))
ion = vls.Species("i", 1, 1, 1, (-1, -1), (2, 2))
with vls.session():
    sim = vls.Simulation(grid, [ion])
    hook = vls.bc.PrescribedInflow("x_low", 0, np.zeros((2, 8, 8, 8)))
    sim.add(hook)
    sim.initialize()
del sim, hook
try:
    vls.initialize()
except RuntimeError:
    pass
else:
    raise AssertionError("Kokkos was restarted")
"""], check=True)


def test_diagnostic_registration(grid):
    sim = vls.Simulation(grid, [ion])
    for period in (0, -1, True, 1.5, "4", None):
        with pytest.raises(ValueError, match="positive integer"):
            sim.add_diagnostic(print, period=period)
    with pytest.raises(TypeError, match="callable"):
        sim.add_diagnostic(None, period=1)
    with pytest.raises(ValueError):
        sim.run(-1)


class NativeCalls:
    """Record batches and diagnostic computations on a real native simulation."""

    def __init__(self, native):
        self.native = native
        self.batches = []
        self.computed = []

    def __getattr__(self, name):
        return getattr(self.native, name)

    def advance(self, nsteps):
        self.batches.append(nsteps)
        self.native.advance(nsteps)

    def compute_diagnostics(self):
        self.native.compute_diagnostics()
        self.computed.append(self.step_index)


def test_diagnostic_schedule(grid):
    sim = vls.Simulation(grid, [ion])
    sim.dt = 1e-4
    sim.set_eta(np.ones(grid.shape[:2]))
    calls = sim._sim = NativeCalls(sim._sim)
    events = []

    class Recorder:
        def __call__(self, state):
            assert state is sim
            assert calls.computed[-1] == state.step_index
            events.append(("six", state.step_index))

    def record_four(state):
        assert calls.computed[-1] == state.step_index
        events.append(("four", state.step_index))

    sim.add_diagnostic(Recorder(), period=6, initial=True, final=True)
    sim.add_diagnostic(record_four, period=4)
    sim.initialize()
    assert events == [("six", 0)]
    sim.run(3)
    sim.step()
    sim.advance(3)
    sim.run(5, finalize_output=True)
    assert events == [
        ("six", 0), ("four", 4), ("six", 6), ("four", 8),
        ("six", 12), ("four", 12),
    ]
    assert calls.batches == [3, 1, 2, 1, 1, 4]
    assert calls.computed == [0, 4, 6, 8, 12]
    sim.run(1, finalize_output=True)
    sim.run(0, finalize_output=True)
    assert events[6:] == [("six", 13)]
    assert calls.computed[5:] == [13]
    assert calls.batches[6:] == [1]


def test_run_without_diagnostics(grid):
    sim = vls.Simulation(grid, [ion])
    sim.set_eta(np.ones(grid.shape[:2]))
    calls = sim._sim = NativeCalls(sim._sim)
    sim.initialize()
    sim.run(13, finalize_output=True)
    assert sim.step_index == 13
    assert calls.batches == [13]
    assert calls.computed == []


def test_numpy_diagnostic_without_h5py():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules["h5py"] = None
import numpy as np
import vlasolver as vls

with vls.session():
    grid = vls.Grid((8, 9, 4, 6), 3, (0, 0), (1, 1))
    ion = vls.Species("i", 1, 1, 1, (-2, -3), (4, 6))
    sim = vls.Simulation(grid, [ion])
    sim.dt = 0.001
    sim.set_eta(np.ones(grid.shape[:2]))
    sim.set_f(0, np.full(grid.shape, 1 / 24))
    sim.add(vls.bc.Periodic(axis=0))
    sim.add(vls.bc.Periodic(axis=1))
    samples = []

    def mean_density(state):
        g = state.grid.ngc
        samples.append((state.time, state.get_n(0)[g:-g, g:-g].mean()))

    sim.add_diagnostic(mean_density, period=2, initial=True, final=True)
    sim.initialize()
    sim.run(3, finalize_output=True)
    np.testing.assert_allclose(samples, [(0, 1), (0.002, 1), (0.003, 1)])
"""], check=True)
