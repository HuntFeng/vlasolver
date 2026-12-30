from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

import vlasolver as v


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    folder = tmp_path_factory.mktemp("snapshot")
    script = Path(__file__).parent / "snapshot_cases.py"
    subprocess.run([sys.executable, str(script), str(folder)], check=True)
    return folder


def test_series(cases):
    folder = cases / "uniform"
    run = v.open(folder)
    assert len(run) == len(v.open(folder / "output.hdf.series")) == 4
    for step in (0, 1, 3, 2, 0):
        snapshot = run[step]
        mesh = snapshot.mesh
        expected = np.load(folder / f"{step}.npz")
        assert snapshot.step == step and snapshot.time == pytest.approx(step * 0.001)
        assert snapshot.field_time == pytest.approx(max(0, step - 0.5) * 0.001)
        assert snapshot.domain == ((0, 0), (1, 1))
        assert not snapshot.unavailable
        np.testing.assert_array_equal(mesh.keys, expected["keys"])
        np.testing.assert_array_equal(mesh.centers, expected["centers"])
        np.testing.assert_array_equal(mesh.widths, expected["widths"])
        np.testing.assert_array_equal(snapshot["phi"].values, expected["phi"])
        np.testing.assert_array_equal(snapshot["E"].values, expected["E"])
        assert snapshot["E"].components == ("x", "y")
        assert snapshot["n"].species == "ion"
        assert snapshot["phi"].mesh is mesh
        assert mesh.areas.sum() == 1
        assert snapshot["phi"].values @ mesh.areas == pytest.approx(2.5)
        sp = snapshot.species["ion"]
        assert sp.velocity.n == (4, 4)
        assert "values" not in vars(sp.distribution)
        assert sp.distribution.values.shape == (len(mesh.keys), 4, 4)
        with h5py.File(snapshot.path) as h:
            assert h["VTKHDF/CellData/E"].shape == (len(mesh.keys), 3)
            assert h["VTKHDF/Types"].shape == (len(mesh.keys),)
            np.testing.assert_array_equal(
                h["VLASolver/species/0/vx_edges"], sp.velocity.edges[0]
            )
    assert run[-1]["E"].structured.shape == (16, 16, 2)


def test_legacy_files(tmp_path):
    attrs = dict(step=3, time=0.2, ngc=2, n=(4, 3, 2, 3), origin=(1, 0), size=(2, 2))
    phi = np.arange(56.0).reshape(8, 7)
    f = np.arange(56 * 6 * 7.0).reshape(8, 7, 6, 7)
    with v.io.HDF5Writer(tmp_path, "old") as writer:
        writer.write(3, dict(phi=phi, fi=f), attrs=attrs)
    s = v.open(tmp_path)[0]
    np.testing.assert_array_equal(s["phi"].structured, phi[2:-2, 2:-2])
    np.testing.assert_array_equal(s["fi"].structured, f[2:-2, 2:-2, 2:-2, 2:-2])
    assert {"solid", "field_time", "velocity", "species"} <= set(s.unavailable)


@pytest.mark.parametrize("step", [0, 1, 2, 3])
def test_conservative_conversion(cases, step):
    snap = v.open(cases / "uniform")[step]
    mesh = snap.mesh
    for shape in [(1, 1), (8, 16), (32, 32), (23, 37)]:
        for key in ("phi", "E", "n"):
            field = snap[key]
            expected = np.tensordot(mesh.areas, field.values, axes=1)
            result = field.to_uniform(shape)
            np.testing.assert_allclose(result.mean(axis=(0, 1)), expected, atol=1.0e-12)
            if key == "E":
                np.testing.assert_allclose(result[..., 0], -2.0, atol=1.0e-8)
        x, y = mesh.centers.T
        np.testing.assert_allclose(snap["phi"].values, 2 * x + 3 * y, atol=1.0e-8)
    with pytest.raises(ValueError):
        snap["phi"].to_uniform((0, 3))


@pytest.mark.parametrize("step", [0, 1, 2, 3])
def test_native_plots(cases, step):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure
    from matplotlib.collections import PolyCollection
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    snapshot = v.open(cases / "uniform")[step]
    mesh, phi = snapshot.mesh, snapshot["phi"]
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax, other = fig.subplots(1, 2)
    artist = phi.plot(ax=ax, cmap="coolwarm")
    outlines = mesh.plot(ax=ax)
    assert artist.axes is ax and outlines.axes is ax
    keep = ~mesh.solid
    cells = PolyCollection(
        mesh.vertices[keep], array=phi.values[keep], cmap="coolwarm", edgecolors="none"
    )
    other.add_collection(cells)
    other.autoscale_view()
    other.set_aspect("equal")
    canvas.draw()
    np.testing.assert_array_equal(artist.get_facecolors(), cells.get_facecolors())
    np.testing.assert_allclose(
        [p.vertices[:4] for p in artist.get_paths()], mesh.vertices[keep]
    )
    ex = snapshot["E"].plot(ax=other, component="x")
    np.testing.assert_array_equal(ex.get_array(), snapshot["E"].values[:, 0])
    assert "values" not in vars(snapshot.species["ion"].distribution)


def test_non_aligned_overlap(tmp_path):
    # A half-domain jump at x=1 falls inside the middle output column.
    with v.io.HDF5Writer(tmp_path) as writer:
        writer.write(
            0,
            dict(phi=np.array([1.0, 5.0])),
            attrs=dict(step=0, n=(2, 1), ngc=0, origin=(-2.0, 2.0), size=(6.0, 1.0)),
        )
    field = v.open(tmp_path)[0]["phi"]
    np.testing.assert_allclose(field.to_uniform((3, 2)), [[1, 1], [3, 3], [5, 5]])
    with pytest.raises(ValueError, match="mask"):
        field.to_uniform((4, 4), mask_solid=True)
