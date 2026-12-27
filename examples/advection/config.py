"""Grid and file locations for the archived advection runs."""

from pathlib import Path

Lx, Ly = 1.0, 0.5
ny = 256
nx = 2 * ny
G = 3
CENTER_X = 0.375
RADIUS = 0.125
is_include_circle = True

archive_dir = Path(__file__).resolve().parent
plot_step = 512
resolutions = (16, 32, 64, 128)

animation_dir = archive_dir.parents[1] / "data/advection"
total_steps = 1536
frame_interval = 150
start_step = 0
