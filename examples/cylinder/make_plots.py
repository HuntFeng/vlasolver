import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

import vlasolver as vls
from config import CENTER_X, RADIUS, parse_config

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
is_include_circle = True

file_path = os.path.dirname(os.path.realpath(__file__))
snapshot = vls.open(f"{cfg.out_dir}/output_{step:06d}.h5")[0]
ni = snapshot["ni"].structured
Ex = snapshot["Ex"].structured
phi = snapshot["phi"].structured
x = np.unique(snapshot.mesh.centers[:, 0])
y = np.unique(snapshot.mesh.centers[:, 1])
X, Y = np.meshgrid(x, y, indexing="ij")


def add_circle(ax):
    if is_include_circle:
        ax.add_patch(
            Wedge(
                center=(CENTER_X, 0),
                r=RADIUS,
                theta1=0,
                theta2=180,
                facecolor="white",
                edgecolor="k",
                linewidth=2,
            )
        )


fig, ax = plt.subplots(figsize=(6, 3))
artist = snapshot["ni"].plot(ax=ax, cmap="jet")
fig.colorbar(artist, ax=ax)
ax.set_title("$n_i$")
add_circle(ax)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
fig.tight_layout()
fig.savefig(f"{file_path}/number_density.png")

fig, ax = plt.subplots(figsize=(6, 3))
artist = snapshot["phi"].plot(ax=ax, cmap="jet")
fig.colorbar(artist, ax=ax)
ax.set_title("$e\\phi/2k_BT_i$")
add_circle(ax)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
fig.tight_layout()
fig.savefig(f"{file_path}/potential.png")

fig, ax = plt.subplots(figsize=(6, 3))
artist = snapshot["Ex"].plot(ax=ax, cmap="jet")
fig.colorbar(artist, ax=ax)
ax.set_title("$eE_x/m_ev_{th,e}\\omega_{pe}$")
add_circle(ax)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
fig.tight_layout()
fig.savefig(f"{file_path}/electric_field.png")

plt.figure()
plt.plot(x, Ex[:, 0], "o-", label="$y=0$")
plt.plot(x, Ex[:, -1], "o-", label=f"$y={Ly:g}$")
plt.xlabel("$x/L_x$")
plt.ylabel("$E_x$")
plt.legend()
plt.tight_layout()
plt.savefig(f"{file_path}/electric_field_profiles.png")

plt.figure()
plt.plot(x, phi[:, 0], "o-", label="$y=0$")
plt.plot(x, phi[:, -1], "o-", label=f"$y={Ly:g}$")
plt.xlabel("$x/L_x$")
plt.ylabel("$\\phi$")
plt.legend()
plt.tight_layout()
plt.savefig(f"{file_path}/potential_profiles.png")

plt.show()
