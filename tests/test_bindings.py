"""End-to-end tests of the installed Python extension."""

import subprocess
import sys

import h5py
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
    return vls.Grid(n=(8, 9), ngc=3, origin=(0.0, 0.0), size=(1.0, 1.0))


ion = vls.Species(
    "i", 2.0, 1.0, 1.0, vls.VelocityGrid(n=(3, 4), origin=(-3.0, -2.0), size=(6.0, 4.0))
)
electron = vls.Species(
    "e",
    1.0,
    -1.0,
    1.0,
    vls.VelocityGrid(n=(3, 4), origin=(-1.0, -1.0), size=(2.0, 2.0)),
)


def test_layout_and_species(grid):
    assert grid.shape == (14, 15)
    sim = vls.Simulation(grid, [ion, electron, ion])
    assert sim.distribution_shape == (14, 15, 9, 10)
    spatial = grid.shape
    phi = np.arange(np.prod(spatial), dtype=float).reshape(spatial)
    sim.set_potential(phi)
    sim.set_permittivity(plus=np.full(spatial, 2.0), minus=phi + 1)
    sim.set_surface(np.ones(spatial))
    f = np.arange(np.prod(sim.distribution_shape), dtype=float).reshape(
        sim.distribution_shape
    )
    sim.set_f(0, f)
    sim.set_f(1, np.full(sim.distribution_shape, 3.0))
    f0 = f.copy()
    f.fill(0)
    sim.initialize()

    np.testing.assert_array_equal(sim.get_phi(), phi)
    np.testing.assert_array_equal(sim.get_eps_p(), 2.0)
    np.testing.assert_array_equal(sim.get_eps_m(), phi + 1)
    result = sim.get_f(0)
    assert result.flags.c_contiguous and result.dtype == np.float64
    np.testing.assert_array_equal(result, f0)
    result.fill(-1)
    np.testing.assert_array_equal(sim.get_f(0), f0)
    np.testing.assert_array_equal(sim.get_f(2), 0.0)
    g = grid.ngc
    density = f0[:, :, g:-g, g:-g].sum(axis=(2, 3)) * 2
    np.testing.assert_allclose(sim.get_n(0), density)
    np.testing.assert_allclose(sim.get_n(1), 12.0)
    np.testing.assert_allclose(sim.get_rho(), density - 12.0)


def test_immersed_hooks_keyword_only():
    bc.AbsorbingWall(species=0)
    with pytest.raises(TypeError):
        bc.AbsorbingWall(0)
    with pytest.raises(TypeError):
        vls.CylinderCharge(1.0, -0.25)
    with pytest.raises(TypeError):
        vls.SurfaceCharge(-0.25)
    with pytest.raises(TypeError):
        vls.SurfaceCharge(sigma0=-0.25, object=1)


def test_hooks_and_steps(grid):
    sim = vls.Simulation(grid, [ion, electron])
    sim.dt = 1e-4
    sim.set_surface(np.ones(grid.shape))
    g = grid.ngc
    profile = np.ones((grid.shape[0], g, *sim.distribution_shape[2:]))
    inflow = bc.PrescribedInflow("y_high", species=0, f=profile)
    inflow.set_scale(2.0)
    sim.add(bc.ZeroInflow("y_low"))
    sim.add(bc.AbsorbingWall())
    sim.add(inflow)
    sim.add(bc.ElectronInflowScale("y_high", electron=1, ion=0))
    sim.add(bc.Periodic(axis=0))
    charge = vls.SurfaceCharge(sigma0=-0.25)
    sim.add(charge)
    sim.initialize()
    np.testing.assert_array_equal(sim.get_f(0)[:, -g:, g:-g, g:-g], 2.0)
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
        sim.time = 1.0


@pytest.mark.parametrize("solver", [vls.Poisson1stOrder, vls.Poisson2ndOrder])
def test_field_solve(grid, solver):
    sim = vls.Simulation(grid, [ion])
    sim.set_surface(np.ones(grid.shape))
    sim.set_permittivity(plus=np.ones(grid.shape), minus=np.full(grid.shape, 1000.0))
    sim.add(bc.Potential(x=("dirichlet", 1.0), y=("dirichlet", 1.0)))
    sim.set_poisson_solver(solver(tol=1e-8))
    sim.initialize()
    np.testing.assert_allclose(sim.get_phi(), 1.0, atol=1e-6)
    field = sim.get_E()
    np.testing.assert_allclose(field, 0.0, atol=1e-5)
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
        sim.set_f(1, np.ones(sim.distribution_shape))
    with pytest.raises(ValueError):
        sim.set_surface(np.ones(grid.n))
    with pytest.raises(ValueError):
        sim.set_f(0, np.ones(grid.shape))
    sim.set_surface(np.ones(grid.shape))
    sim.initialize()
    np.testing.assert_array_equal(sim.get_rho(), -1.0)


def test_session_cleanup():
    # Exercise finalization with live names in a separate Kokkos process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import numpy as np
import vlasolver as vls
grid = vls.Grid((4, 4), 2, (0, 0), (1, 1))
ion = vls.Species("i", 1, 1, 1, vls.VelocityGrid(n=(4, 4), origin=(-1, -1), size=(2, 2)))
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
""",
        ],
        check=True,
    )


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
    sim.set_surface(np.ones(grid.shape))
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
    sim.run(3, finalize_output=False)
    sim.step()
    sim.advance(3)
    sim.run(5, finalize_output=True)
    assert events == [
        ("six", 0),
        ("four", 4),
        ("six", 6),
        ("four", 8),
        ("six", 12),
        ("four", 12),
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
    sim.set_surface(np.ones(grid.shape))
    calls = sim._sim = NativeCalls(sim._sim)
    sim.initialize()
    sim.run(13, finalize_output=True)
    assert sim.step_index == 13
    assert calls.batches == [13]
    assert calls.computed == []


def test_numpy_diagnostic_without_h5py():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["h5py"] = None
import numpy as np
import vlasolver as vls

with vls.session():
    grid = vls.Grid((8, 9), 3, (0, 0), (1, 1))
    ion = vls.Species("i", 1, 1, 1, vls.VelocityGrid(n=(4, 6), origin=(-2, -3), size=(4, 6)))
    sim = vls.Simulation(grid, [ion])
    sim.dt = 0.001
    sim.set_surface(np.ones(grid.shape))
    sim.set_f(0, np.full(sim.distribution_shape, 1 / 24))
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
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("async_", [False, True])
def test_hdf5_layout(grid, tmp_path, async_):
    from dataclasses import dataclass
    import weakref

    @dataclass
    class Config:
        nx: int = 8
        dt: float = 0.125
        label: str = "test"

    sim = vls.Simulation(grid, [ion, electron])
    phi = np.arange(np.prod(grid.shape), dtype=float).reshape(grid.shape)
    f = np.arange(np.prod(sim.distribution_shape), dtype=float).reshape(
        sim.distribution_shape
    )
    sim.dt = Config.dt
    sim.set_potential(phi)
    sim.set_surface(phi + 1)
    sim.set_f(0, f)
    sim.set_f(1, f + 2)
    get_f = sim.get_f
    copies = []

    def tracked_f(i):
        assert all(ref() is None for ref in copies)
        data = get_f(i)
        copies.append(weakref.ref(data))
        return data

    sim.get_f = tracked_f
    sim.get_rho = lambda: pytest.fail("unrequested field")
    sim.get_diagnostic = lambda name: {"custom": phi + 3}[name]
    fields = ["phi", "eta", "ni", "fi", "fe", "custom", "derived"]
    folder = tmp_path / "results"
    diag = vls.Diagnostic(
        fields[:-1],
        period=2,
        path=folder,
        attrs=Config(),
        prefix="test",
        format="h5",
        derived={"derived": lambda sim: sim.get_phi() * 2},
        async_write=async_,
    )
    sim.add_diagnostic(diag)
    sim.initialize()
    diag.writer.flush()

    assert len(copies) == 2
    with h5py.File(folder / "test_000000.h5") as output:
        for name, value in dict(
            vars(Config()),
            step=0,
            time=0.0,
            n=grid.n + ion.velocity.n,
            ngc=grid.ngc,
            origin=grid.origin,
            size=grid.size,
        ).items():
            np.testing.assert_array_equal(output.attrs[name], value)
        group = output["VTKHDF/CellData"]
        assert set(group) == set(fields)
        expected = [phi, phi + 1, sim.get_n(0), f, f + 2, phi + 3, phi * 2]
        for name, data in zip(fields, expected):
            assert group[name].dtype == np.float64
            np.testing.assert_array_equal(group[name][:], data.ravel())


def test_async_snapshot_during_advance(grid, tmp_path, monkeypatch):
    from threading import Event

    sim = vls.Simulation(grid, [ion])
    sim.dt = 1e-4
    sim.set_surface(np.ones(grid.shape))
    started, release = Event(), Event()
    diag = vls.Diagnostic(["eta"], period=3, path=tmp_path, format="h5")
    writer = diag.writer
    write = writer._write

    def blocked_write(*args, **kwargs):
        started.set()
        assert release.wait(10)
        write(*args, **kwargs)

    monkeypatch.setattr(writer, "_write", blocked_write)
    sim.add_diagnostic(diag)
    try:
        sim.initialize()
        assert started.wait(10)
        sim.step()
        assert sim.step_index == 1
        sim.set_surface(np.full(grid.shape, 2.0))
    finally:
        release.set()
    sim.run(1, finalize_output=True)

    for step, value in [(0, 1.0), (2, 2.0)]:
        with h5py.File(tmp_path / f"output_{step:06d}.h5") as output:
            np.testing.assert_array_equal(output["VTKHDF/CellData/eta"][:], value)


def test_async_error_on_exit(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import vlasolver as vls

def fail(*args):
    raise OSError("disk full")

try:
    with vls.session():
        grid = vls.Grid((4, 4), 2, (0, 0), (1, 1))
        sim = vls.Simulation(grid, [vls.Species("i", 1, 1, 1, vls.VelocityGrid(n=(4, 4), origin=(-1, -1), size=(2, 2)))])
        diag = vls.Diagnostic(["eta"], path=sys.argv[1])
        diag.writer._write = fail
        sim.add_diagnostic(diag)
        sim.initialize()
except OSError as exc:
    assert str(exc) == "disk full"
else:
    raise AssertionError("missing async failure")
""",
            str(tmp_path),
        ],
        check=True,
    )


def test_derived_field_schedule(grid, tmp_path):
    """Refresh Python diagnostics for initial, periodic and off-period final output."""

    sim = vls.Simulation(grid, [ion])
    sim.dt = 0.125
    sim.set_surface(np.ones(grid.shape))
    calls = []

    def sample(sim):
        calls.append(sim.step_index)
        return np.full(grid.shape, 1.0 + sim.time)

    sim.add_diagnostic(
        vls.Diagnostic(
            derived={"sample": sample},
            period=2,
            path=tmp_path,
            prefix="diag",
            format="h5",
        )
    )
    sim.initialize()
    sim.run(3)

    assert calls == [0, 2, 3]
    for step in calls:
        with h5py.File(tmp_path / f"diag_{step:06d}.h5") as output:
            values = output["VTKHDF/CellData/sample"][:]
            np.testing.assert_array_equal(
                values, np.full(np.prod(grid.shape), 1.0 + step * sim.dt)
            )


def test_coordinates():
    grid = vls.Grid((8, 9), 3, (-2.0, 4.0), (4.0, 9.0))
    x, y = grid.centers()
    assert (x.shape, y.shape) == ((14, 1), (1, 15))
    assert (x[0, 0], y[0, 0]) == grid.center(0, 0) == (-3.25, 1.5)
    xi, yi = grid.centers(ghosts=False)
    np.testing.assert_array_equal(xi, x[3:-3])
    np.testing.assert_array_equal(yi, y[:, 3:-3])
    vx, vy = grid.velocity_centers(ion)
    np.testing.assert_array_equal(vx, [[-2], [0], [2]])
    np.testing.assert_array_equal(vy, [[-1.5, -0.5, 0.5, 1.5]])
    vx, vy = grid.velocity_centers(electron, ghosts=True)
    assert (vx.shape, vy.shape) == ((9, 1), (1, 10))
    assert vx[3, 0] == pytest.approx(-2 / 3)
    assert vy[0, 0] == -2.25


def test_field_contract(grid):
    sim = vls.Simulation(grid, [ion])
    shape = grid.shape
    fields = [np.full(shape, float(i)) for i in range(1, 5)]
    sim.set_surface(fields[0])
    sim.set_potential(fields[1])
    sim.set_permittivity(*fields[2:])
    for field in fields:
        field.fill(0)
    for invalid in (
        1.0,
        lambda x: x,
        memoryview(fields[0]),
        np.ones(grid.n),
        np.ones(shape, dtype="f4"),
        np.ones(shape, order="F"),
        np.ones((*shape, 2))[:, :, 0],
    ):
        for setter in (
            sim.set_surface,
            sim.set_potential,
            lambda a: sim.set_permittivity(fields[0], a),
            lambda a: sim.set_permittivity(a, fields[0]),
        ):
            with pytest.raises((ValueError, TypeError)):
                setter(invalid)
    for i, getter in enumerate(
        (sim.get_eta, sim.get_phi, sim.get_eps_p, sim.get_eps_m), 1
    ):
        np.testing.assert_array_equal(getter(), np.full(shape, i))


def test_segmented_files(grid, tmp_path):
    sim = vls.Simulation(grid, [ion])
    sim.dt = 1e-4
    sim.set_surface(np.ones(grid.shape))
    calls = sim._sim = NativeCalls(sim._sim)
    for prefix, period in [("fields", 3), ("endpoints", None)]:
        sim.add_diagnostic(
            vls.Diagnostic(["eta"], period, path=tmp_path, prefix=prefix, format="h5")
        )
    sim.initialize()
    sim.step()
    sim.advance(1)
    sim.run(2, finalize_output=False)
    sim.run(2)
    sim.run(0)
    assert calls.computed == [0, 3, 6]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "endpoints_000000.h5",
        "endpoints_000006.h5",
        "fields_000000.h5",
        "fields_000003.h5",
        "fields_000006.h5",
    ]


def test_invalid_diagnostic():
    with pytest.raises(ValueError):
        vls.Diagnostic()
    with pytest.raises(ValueError):
        vls.Diagnostic(["eta"], format="unknown")
    for period in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            vls.Diagnostic(["eta"], period)


def test_standalone_writer(tmp_path):
    from vlasolver.io import HDF5Writer

    data = {"a": np.arange(6.0).reshape(2, 3)}
    attrs = {"values": [1.0, 2.0]}
    with HDF5Writer(tmp_path) as writer:
        writer.write(1234567, data, attrs=attrs)
        data["a"].fill(0.0)
        attrs["values"][0] = 0.0
    with h5py.File(tmp_path / "output_1234567.h5") as output:
        np.testing.assert_array_equal(output["VTKHDF/CellData/a"][:], np.arange(6.0))
        np.testing.assert_array_equal(output.attrs["values"], [1.0, 2.0])


@pytest.mark.parametrize("action", ["write", "flush", "close"])
def test_writer_failure(tmp_path, action):
    from vlasolver.io import HDF5Writer

    with HDF5Writer(tmp_path) as writer:
        writer.write(1, {"bad": np.array(["invalid"])})
        with pytest.raises((TypeError, ValueError, OSError)):
            if action == "write":
                writer.write(2, {"ok": np.ones(1)})
            else:
                getattr(writer, action)()
    assert not list(tmp_path.glob("*.h5"))


@pytest.mark.parametrize("solver", [vls.Poisson1stOrder, vls.Poisson2ndOrder])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_gradient_sign_and_spacing(solver, axis):
    def exact(x, y):
        return 1.5 * x - 0.7 * y + 2.0

    grid = vls.Grid(
        n=(8, 9),
        lower=(0.0, 0.0),
        upper=(2.0, 3.0),
        boundary_conditions={
            axis: bc.Neumann(1.5 if axis == "x" else -0.7),
            "y" if axis == "x" else "x": bc.Dirichlet(exact),
        },
    )
    sim = vls.Simulation(grid, [ion])
    sim.set_poisson_solver(solver(tol=1e-10))
    sim.initialize()
    np.testing.assert_allclose(sim.get_phi(), exact(*grid.centers()), atol=1e-7)


def test_profiles_and_time():
    calls = []

    def static(x, y):
        calls.append("static")
        return x + y

    def timed(x, y, t):
        calls.append(t)
        return t + x

    grid = vls.Grid(
        (6, 7),
        3,
        (0.0, 0.0),
        (2.0, 1.0),
        boundary_conditions={
            "x_low": bc.Dirichlet(static),
            "x_high": "dirichlet",
            "y_low": bc.Dirichlet(timed),
            "y_high": bc.Dirichlet(np.arange(12.0)),
        },
    )
    sim = vls.Simulation(grid, [ion])
    sim.set_poisson_solver(vls.Poisson1stOrder())
    sim.dt = 0.02
    sim.initialize()
    sim.advance(2)
    assert calls == ["static", 0.0, 0.01, 0.03]
    x, y = grid.centers()
    phi = sim.get_phi()
    np.testing.assert_allclose(phi[:3], (x + y)[:3])
    np.testing.assert_allclose(phi[3:-3, 0], x[3:-3, 0] + 0.03)
    np.testing.assert_allclose(phi[3:-3, -1], np.arange(3, 9))


def test_face_validation():
    for conditions in [
        {"x": "neumann", "x_low": "symmetric"},
        {"x_low": "periodic"},
        {"y": bc.Open()},
        {"z": "periodic"},
    ]:
        with pytest.raises(ValueError):
            vls.Grid((4, 4), 2, (0.0, 0.0), (1.0, 1.0), boundary_conditions=conditions)
    for conditions in [
        {"y_high": bc.Periodic()},
        {"x": "dirichlet"},
        {"y": bc.Symmetric()},
    ]:
        with pytest.raises(ValueError):
            vls.Species(
                "e",
                1.0,
                -1.0,
                1.0,
                vls.VelocityGrid(n=(2, 2), origin=(-1.0, -1.0), size=(2.0, 2.0)),
                conditions,
            )


def test_quarter_faces(grid):
    from dataclasses import replace

    g = grid.ngc
    nx, ny = grid.shape
    right = np.full((g, ny, *ion.velocity.n), 7.0)
    top = np.full((nx, g, *ion.velocity.n), 12.0)
    particle = replace(
        ion,
        boundary_conditions={
            "x_low": "reflecting",
            "y_low": "reflecting",
            "x_high": bc.Injecting(right),
            "y_high": bc.Injecting(lambda x, y, vx, vy: 12.0 + 0.0 * vy),
        },
    )
    sim = vls.Simulation(grid, [particle])
    f = np.arange(np.prod(sim.distribution_shape), dtype=float).reshape(
        sim.distribution_shape
    )
    sim.set_f(0, f)
    sim.initialize()
    # Reference rules from the original QuarterDomain kernel, including
    # outgoing and zero velocity bins at all four corners.
    expected = f.copy()
    vx, vy = grid.velocity_centers(ion)
    for i, j in np.ndindex(nx, ny):
        ii = 2 * g - 1 - i if i < g else min(i, nx - g - 1)
        jj = 2 * g - 1 - j if j < g else min(j, ny - g - 1)
        out = f[ii, jj, g:-g, g:-g]
        if i < g:
            out = out[::-1, :]
        if j < g:
            out = out[:, ::-1]
        if i >= nx - g:
            out = np.where(vx < 0, right[i - nx + g, j], out)
        elif j >= ny - g:
            out = np.where(vy < 0, top[i, j - ny + g], out)
        expected[i, j, g:-g, g:-g] = out
    np.testing.assert_array_equal(sim.get_f(0), expected)


@pytest.mark.parametrize("model", [bc.UniformCharge, bc.LocalCharge])
def test_charge_conservation(model):
    from dataclasses import replace

    particles = [
        replace(p, boundary_conditions={"x": "periodic", "y": "absorbing"})
        for p in (ion, electron)
    ]
    grid = vls.Grid(
        (12, 12),
        3,
        (0.0, 0.0),
        (3.0, 6.0),
        boundary_conditions={"x": "periodic", "y": "dirichlet"},
    )
    wall = vls.ImmersedObject(
        lambda x, y: y - 1.0,
        bc.Dielectric(4.0, model(0.25)),
        {"i": bc.Absorbing(), "e": "absorbing"},
    )
    sim = vls.Simulation(grid, particles, objects=[wall])
    g = grid.ngc
    x, y = grid.centers()
    for sp in (0, 1):
        f = np.zeros(sim.distribution_shape)
        f[g:-g, g + 2 : g + 5, g:-g, g : g + 2] = 1 + x[g:-g, :, None, None]
        sim.set_f(sp, f)
    sim.dt = 0.01
    sim.initialize()

    def total():
        sigma = sim.get_surface_charge(wall)
        return sigma * 3 if model is bc.UniformCharge else sigma.sum() * grid.dx

    assert total() == pytest.approx(0.75)
    sim.compute_diagnostics()
    assert total() == pytest.approx(0.75)

    def plasma():
        return sim.get_rho()[g:-g, g + 2 : -g].sum() * grid.dx * grid.dy

    before = plasma()
    sim.advance(2)
    assert total() > 0.75
    assert total() - 0.75 == pytest.approx(before - plasma(), abs=1e-11)


def test_per_species_faces(grid):
    from dataclasses import replace

    g = grid.ngc
    seen = []

    def source(x, y, vx, vy):
        seen.append(vx.copy())
        return x + y + vx + vy + 10.0

    ions = replace(
        ion,
        boundary_conditions={
            "x_low": bc.Injecting(source),
            "x_high": "absorbing",
            "y": "reflecting",
        },
    )
    electrons = replace(electron, boundary_conditions={"x": "open", "y": "periodic"})
    sim = vls.Simulation(grid, [ions, electrons])
    sim.set_f(0, np.ones(sim.distribution_shape))
    f = np.arange(np.prod(sim.distribution_shape), dtype=float).reshape(
        sim.distribution_shape
    )
    sim.set_f(1, f)
    sim.initialize()
    vx, vy = grid.velocity_centers(ions)
    np.testing.assert_array_equal(seen, [vx])
    x, y = grid.centers()
    result = sim.get_f(0)
    np.testing.assert_allclose(
        result[0, g, g:-g, g:-g],
        np.where(vx > 0, x[0, 0] + y[0, g] + vx + vy + 10, 1.0),
    )
    np.testing.assert_array_equal(
        result[-1, g, g:-g, g:-g], np.broadcast_to(vx >= 0, ion.velocity.n)
    )
    np.testing.assert_array_equal(
        sim.get_f(1)[0, 0, g:-g, g:-g], f[g, -2 * g, g:-g, g:-g]
    )


def test_rough_wall_bottom_ghosts():
    grid = vls.Grid(
        (16, 12),
        3,
        (0.0, 0.0),
        (4.0, 3.0),
        boundary_conditions={
            "x": "periodic",
            "y_low": bc.Dirichlet(2.0),
            "y_high": "dirichlet",
        },
    )
    x, y = grid.centers()
    eta = (x - 2.0) ** 2 + y**2 - 0.7**2
    wall = vls.ImmersedObject(eta, bc.Dirichlet(-4.0), bc.Absorbing())
    sim = vls.Simulation(grid, [ion], objects=[wall])
    sim.set_poisson_solver(vls.Poisson1stOrder(omega=1.0))
    sim.initialize()
    g = grid.ngc
    bottom = np.s_[g:-g, :g]
    np.testing.assert_array_equal(
        sim.get_phi()[bottom], np.where(eta[bottom] < 0, -4.0, 2.0)
    )
    assert np.isfinite(sim.get_f(0)).all()
    assert sim.get_normal()[g + 8, g + 2, 1] > 0.0
    with pytest.raises(KeyError):
        sim.get_surface_charge(wall)


def test_object_diagnostics(tmp_path):
    grid = vls.Grid(
        (12, 12),
        3,
        (0.0, 0.0),
        (3.0, 3.0),
        boundary_conditions={"x": "periodic", "y": "dirichlet"},
    )
    first = vls.ImmersedObject(
        lambda x, y: y - 0.5, bc.Dielectric(2.0, bc.LocalCharge(-1.0)), bc.Absorbing()
    )
    second = vls.ImmersedObject(
        lambda x, y: 2.5 - y, bc.Dielectric(4.0, bc.UniformCharge(3.0)), bc.Absorbing()
    )
    sim = vls.Simulation(grid, [ion], objects=[first, second])
    sim.add_diagnostic(
        vls.Diagnostic(fields=["sigma"], format="h5", path=tmp_path, async_write=False)
    )
    sim.set_poisson_solver(vls.Poisson1stOrder(omega=1.0))
    sim.initialize()
    g = grid.ngc
    assert sim.get_surface_charge(second) == 3.0
    assert sim.get_eps_m()[g, g] == 2.0
    assert sim.get_eps_m()[g, -g - 1] == 4.0
    assert sim.get_jump_b()[g, g + 2] == 1.0
    assert sim.get_jump_b()[g, -g - 3] == -3.0
    with h5py.File(tmp_path / "output_000000.h5") as output:
        group = output["VTKHDF/CellData"]
        assert sorted(group) == ["sigma_0", "sigma_1"]
        np.testing.assert_array_equal(
            group["sigma_0"], sim.get_surface_charge(first).ravel()
        )
        np.testing.assert_array_equal(
            group["sigma_1"][:].reshape(grid.shape)[g:-g, -g - 2], 3.0
        )


@pytest.mark.parametrize("model", [bc.UniformCharge, bc.LocalCharge])
def test_curved_surface_charge(model):
    grid = vls.Grid(
        (20, 20),
        3,
        (-2.0, -2.0),
        (4.0, 4.0),
        boundary_conditions={"x": "dirichlet", "y": "dirichlet"},
    )
    x, y = grid.centers()
    radius = np.hypot(x, y)
    eta = radius**2 - 0.75**2
    wall = vls.ImmersedObject(eta, bc.Dielectric(3.0, model()), "absorbing")
    sim = vls.Simulation(grid, [ion], objects=[wall])
    g = grid.ngc
    f = np.zeros(sim.distribution_shape)
    f[:, :, g:-g, g:-g] = ((eta > 0) & (radius < 1.2))[..., None, None]
    sim.set_f(0, f)
    sim.dt = 0.01
    sim.initialize()
    before = sim.get_rho()
    sim.step()
    lost = (before - sim.get_rho())[eta > 0].sum() * grid.dx * grid.dy
    assert lost > 0
    # Analytic normals of the circle, independent of the setup gradient.
    area = np.zeros_like(eta)
    for axis, normal in enumerate((x / radius, y / radius)):
        for shift in (-1, 1):
            exposed = (eta <= 0) & np.roll(eta > 0, shift, axis)
            area[exposed] += grid.dx * abs(normal[exposed])
    assert np.sum(sim.get_surface_charge(wall) * area) == pytest.approx(lost, abs=1e-11)


def test_quarter_potential_corners():
    grid = vls.Grid(
        (8, 9),
        3,
        (0.0, 0.0),
        (1.0, 1.0),
        boundary_conditions={
            "x_low": "symmetric",
            "y_low": "symmetric",
            "x_high": bc.Dirichlet(3.0),
            "y_high": bc.Dirichlet(5.0),
        },
    )
    sim = vls.Simulation(grid, [ion])
    sim.set_poisson_solver(vls.Poisson1stOrder(omega=1.0))
    sim.initialize()
    phi = sim.get_phi()
    g = grid.ngc
    np.testing.assert_array_equal(phi[-g:, :], 3.0)
    np.testing.assert_array_equal(phi[:-g, -g:], 5.0)
    np.testing.assert_array_equal(phi[:g, :g], phi[g : 2 * g, g : 2 * g][::-1, ::-1])


@pytest.mark.parametrize("kind", [vls.Grid, vls.VelocityGrid])
def test_resolved_grids(kind):
    exact = kind(n=(5, 3), origin=(-2, 1), size=(10, 3))
    rounded = kind(widths=(2.1, 1.2), lower=(-2, 1), upper=(8, 4))
    assert rounded.n == exact.n == (5, 3)
    assert rounded.widths == exact.widths == (2.0, 1.0)
    for actual, expected in zip(rounded.centers(), exact.centers()):
        np.testing.assert_array_equal(actual, expected)
    if kind is vls.Grid:
        assert rounded.shape == (11, 9)
        assert (rounded.dx, rounded.dy) == rounded.widths
        assert not hasattr(rounded, "max_level")
        with pytest.raises(TypeError):
            kind(n=(5, 3), lower=(-2, 1), upper=(8, 4), max_level=1)
    else:
        np.testing.assert_array_equal(rounded.edges[0], [-2, 0, 2, 4, 6, 8])
        np.testing.assert_array_equal(rounded.edges[1], [1, 2, 3, 4])
        np.testing.assert_array_equal(rounded.centers()[0][:, 0], [-1, 1, 3, 5, 7])
        np.testing.assert_array_equal(rounded.centers()[1][0], [1.5, 2.5, 3.5])


@pytest.mark.parametrize("kind", [vls.Grid, vls.VelocityGrid])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(n=(2, 2, 3, 4)),
        dict(n=(0, 1)),
        dict(n=(1.5, 2)),
        dict(n=(True, 1)),
        dict(n=(2, 2), widths=(1, 1)),
        dict(widths=(0, 1)),
        dict(widths=(np.inf, 1)),
        dict(n=(1, 2), size=(1, 1)),
        dict(n=(1, 2), upper=(0, 1)),
        dict(n=(1, 2), lower=(np.nan, 0)),
        dict(n=(1, 2), lower=None),
    ],
)
def test_invalid_grids(kind, kwargs):
    with pytest.raises(ValueError):
        kind(**{"lower": (0, 0), "upper": (1, 1), **kwargs})


def test_shared_velocity_counts(grid):
    other = vls.Species(
        "other",
        1.0,
        1.0,
        1.0,
        velocity=vls.VelocityGrid((4, 3), lower=(-1, -1), upper=(1, 1)),
    )
    with pytest.raises(ValueError, match="shared velocity counts"):
        vls.Simulation(grid, [ion, other])


def test_unified_initial_condition():
    grid = vls.Grid(widths=(1 / 16, 1 / 12), lower=(-1, 0), upper=(0, 1))
    sim = vls.Simulation(grid, [ion])
    sim.set_f(0, lambda x, y, vx, vy: 2 + x + y + 0 * vx)
    sim.initialize()
    x, y = grid.centers()
    np.testing.assert_allclose(sim.get_n(0), 24 * (2 + x + y))


def test_recorded_surface_and_velocity(tmp_path):
    grid = vls.Grid((32, 32), lower=(-1, 0), upper=(1, 2))
    geometry = lambda x, y: np.hypot(x, y - 1.0) - 0.25
    wall = vls.ImmersedObject(
        geometry, bc.Dielectric(2.0, bc.LocalCharge(0.2)), "absorbing"
    )
    sim = vls.Simulation(grid, [ion], objects=[wall])
    sim.set_f(0, lambda x, y, vx, vy: 1 + x)
    diag = vls.Diagnostic(["n", "sigma", "f"], path=tmp_path, async_write=False)
    sim.add_diagnostic(diag)
    sim.initialize()
    snapshot = vls.open(tmp_path)[0]
    mesh = snapshot.mesh
    sp = snapshot.species["i"]
    assert sp.velocity == ion.velocity and sp.m == ion.m and sp.q == ion.q
    assert sp.distribution.values.shape == (len(mesh.keys), *ion.velocity.n)
    assert mesh.solid.any() and snapshot.surface["surface"].values.sum() > 0
    assert any(k.startswith("sigma") for k in snapshot.surface)
    n = snapshot["n"]
    uniform = n.to_uniform((15, 21), mask_solid=True)
    assert uniform.mean() * 4 == pytest.approx(
        n.values[~mesh.solid] @ mesh.areas[~mesh.solid]
    )
