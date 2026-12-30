import os

import matplotlib.pyplot as plt
import numpy as np

import vlasolver as vls
from config import parse_config, star as surface

plt.rcParams.update(
    {
        "font.size": 14,  # Base font size
        "axes.labelsize": 16,  # Size for x and y labels
        "axes.titlesize": 16,  # Size for plot titles
        "xtick.labelsize": 14,  # Size for x-axis tick labels
        "ytick.labelsize": 14,  # Size for y-axis tick labels
        "legend.fontsize": 14,  # Size for legend text
        "figure.titlesize": 16,  # Size for figure titles
    }
)

cfg = parse_config()
step = cfg.total_steps
Lx, Ly = cfg.Lx, cfg.Ly
is_include_star = True

file_path = os.path.dirname(os.path.realpath(__file__))
snapshot = vls.open(f"{cfg.out_dir}/output_{step:06d}.h5")[0]
x = np.unique(snapshot.mesh.centers[:, 0])
y = np.unique(snapshot.mesh.centers[:, 1])
X, Y = np.meshgrid(x, y, indexing="ij")

fig, ax = plt.subplots()
artist = snapshot["ni"].plot(ax=ax, cmap="jet")
fig.colorbar(artist, ax=ax)
ax.set_title("$n_i$")
if is_include_star:
    ax.contourf(X, Y, surface(X, Y), levels=[-100, 0], colors="white")
    ax.contour(X, Y, surface(X, Y), levels=[0], colors="black", linewidths=2)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(f"{file_path}/number_density.png")

fig, ax = plt.subplots()
artist = snapshot["phi"].plot(ax=ax, cmap="jet")
fig.colorbar(artist, ax=ax)
ax.set_title("$e\\phi/2k_BT_i$")
if is_include_star:
    ax.contourf(X, Y, surface(X, Y), levels=[-100, 0], colors="white")
    ax.contour(X, Y, surface(X, Y), levels=[0], colors="black", linewidths=2)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(f"{file_path}/potential.png")

plt.show()
