import os

import matplotlib.animation as animation
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

import vlasolver as vls
from config import parse_config, star as surface

plt.rcParams.update(
    {
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.titlesize": 16,
    }
)

cfg = parse_config()
total_steps = cfg.total_steps
frame_interval = cfg.diag_steps
start_step = 0
Lx, Ly = cfg.Lx, cfg.Ly
is_include_star = True

file_path = os.path.dirname(os.path.realpath(__file__))


def load_snapshot(step):
    try:
        return vls.open(f"{cfg.out_dir}/output_{step:06d}.h5")[0]
    except FileNotFoundError:
        return None


first = load_snapshot(start_step)
if first is None:
    raise FileNotFoundError(f"No data found at step {start_step}")

x = np.unique(first.mesh.centers[:, 0])
y = np.unique(first.mesh.centers[:, 1])
X, Y = np.meshgrid(x, y, indexing="ij")


def draw_star(ax):
    ax.contourf(X, Y, surface(X, Y), levels=[-100, 0], colors="white")
    ax.contour(X, Y, surface(X, Y), levels=[0], colors="black", linewidths=2)


# Set up figure and subplots
fig, ax = plt.subplots(2, 2, figsize=(10, 10))

# Preload first frame to create colorbars once
phi0 = first["phi"].structured
ni_norm = mcolors.Normalize(vmin=0, vmax=0.8)
phi_norm = mcolors.Normalize(vmin=phi0.min(), vmax=phi0.max())
Ex_norm = mcolors.Normalize(vmin=-200, vmax=400)
Ey_norm = mcolors.Normalize(vmin=-200, vmax=400)
norms = (ni_norm, phi_norm, Ex_norm, Ey_norm)
keys = ("ni", "phi", "Ex", "Ey")
titles = ("$n_i$", "$e\\phi/2k_BT_i$", "$E_x$", "$E_y$")


def draw_field(panel, field, norm, title):
    field.plot(ax=panel, cmap="jet", vmin=norm.vmin, vmax=norm.vmax)
    if is_include_star:
        draw_star(panel)
    panel.set_title(title)


for panel, key, norm, title in zip(ax.flatten(), keys, norms, titles):
    panel.set_xlim(0, Lx)
    panel.set_ylim(0, Ly)
    panel.set_xlabel("$x/L_x$")
    panel.set_ylabel("$y/L_x$")
    panel.set_aspect("equal")
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap="jet"), ax=panel)
    draw_field(panel, first[key], norm, title)

fig.tight_layout()


def animate(frame):
    current_step = start_step + frame * frame_interval
    snapshot = load_snapshot(current_step)
    if snapshot is None:
        return ()

    # Remove old collections from data axes only (colorbar axes are untouched)
    for _ax in ax.flatten():
        for coll in list(_ax.collections):
            coll.remove()

    for panel, key, norm, title in zip(ax.flatten(), keys, norms, titles):
        draw_field(panel, snapshot[key], norm, f"{title} (Step: {current_step})")

    return ()


num_frames = (total_steps - start_step) // frame_interval + 1

anim = animation.FuncAnimation(
    fig, animate, frames=num_frames, interval=100, repeat=True, blit=False
)

with tqdm(total=num_frames, desc="Rendering animation") as pbar:
    anim.save(
        f"{file_path}/star.mp4",
        progress_callback=lambda i, n: pbar.update(1),
    )
plt.show()
