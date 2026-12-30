"""Generate uniform comparison data for the snapshot reader tests."""

from pathlib import Path
import sys

import numpy as np
import vlasolver as v
from vlasolver import bc


def generate(folder):
    ion = v.Species(
        "ion", 1, 1, 1, v.VelocityGrid((4, 4), lower=(-1, -1), upper=(1, 1))
    )
    exact = bc.Dirichlet(lambda x, y: 2 * x + 3 * y)
    faces = {"x": exact, "y": exact}
    grid = v.Grid((16, 16), lower=(0, 0), upper=(1, 1), boundary_conditions=faces)
    sim = v.Simulation(grid, [ion], dt=0.001, poisson_order=1)
    path = folder / "uniform"
    sim.add_diagnostic(v.Diagnostic(["phi", "E", "n", "f"], path=path, period=1))

    def record(state):
        g = grid.ngc
        centers = np.stack(np.broadcast_arrays(*grid.centers(False)), axis=-1).reshape(
            -1, 2
        )
        widths = np.broadcast_to(grid.widths, centers.shape)
        keys = v.io.uniform_keys(grid.n)
        phi = state.get_phi()[g:-g, g:-g].ravel()
        field = state.get_E()[g:-g, g:-g].reshape(-1, 2)
        np.savez(
            path / f"{state.step_index}.npz",
            centers=centers,
            widths=widths,
            keys=keys,
            phi=phi,
            E=field,
            time=state.time,
        )

    sim.add_diagnostic(record, period=1, initial=True)
    sim.initialize()
    sim.run(3)
    v.io.write_vtu(v.open(path)[0], path / "fallback.vtu")
    snapshot = v.open(path)[0]
    v.io.write_vtu(snapshot, folder / "resampled.vtu", shape=snapshot.mesh.n)
    assert "matplotlib.pyplot" not in sys.modules


if __name__ == "__main__":
    with v.session():
        generate(Path(sys.argv[1]))
