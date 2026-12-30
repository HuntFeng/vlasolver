import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

import vlasolver as vls
from config import parse_config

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
Tr = cfg.Ti / cfg.Te
Lx, Ly = 1.0, 1.0  # normalized coordinates

file_path = os.path.dirname(os.path.realpath(__file__))
snapshot = vls.open(f"{cfg.out_dir}/output_{step:06d}.h5")[0]
ni_field = snapshot["ni"]
ne_field = snapshot["ne"]
ne = ne_field.structured
ni = ni_field.structured
phi = snapshot["phi"].structured / (2 * Tr)
x = np.unique(snapshot.mesh.centers[:, 0])
y = np.unique(snapshot.mesh.centers[:, 1])
X, Y = np.meshgrid(x, y, indexing="ij")


def add_spikes(ax):
    for xc in cfg.spike_centers:
        ax.add_patch(
            Wedge(
                center=(xc, 0),
                r=cfg.spike_radius,
                theta1=0,
                theta2=180,
                facecolor="white",
                edgecolor="k",
                linewidth=2,
                zorder=10,  # ensure the wedge is on top of the contour
            )
        )


fig, ax = plt.subplots()
levels = np.linspace(0, ne.max(), 15)
artist = ne_field.plot(ax=ax, cmap="jet", vmin=0, vmax=float(ne.max()))
fig.colorbar(artist, ax=ax)
ax.contour(
    X, Y, ne, levels=levels, vmin=0, vmax=ne.max(), colors="black", linestyles="solid"
)
add_spikes(ax)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("$n_e$")
fig.savefig(f"{file_path}/number_density_electron.png")

fig, ax = plt.subplots()
rho = ni - ne
artist = ax.contourf(X, Y, rho, cmap="jet", levels=15, vmin=0)
fig.colorbar(artist, ax=ax)
ax.contour(X, Y, rho, levels=15, colors="black", linestyles="solid")
add_spikes(ax)
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("$\\rho$")
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
fig.savefig(f"{file_path}/charge_density.png")

fig, ax = plt.subplots()
levels = np.linspace(np.min(phi), np.max(phi), 15)
artist = ax.contourf(X, Y, phi, levels=levels, cmap="jet")
fig.colorbar(artist, ax=ax)
ax.contour(X, Y, phi, levels=levels, colors="black", linestyles="solid")
add_spikes(ax)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("$e\\phi/2k_BT_i$")
fig.savefig(f"{file_path}/potential.png")

plt.show()
