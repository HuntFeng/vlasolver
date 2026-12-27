import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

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
nx, ny = cfg.n[:2]
G = cfg.ngc
step = cfg.total_steps
Lx, Ly = cfg.Lx, cfg.Ly
is_include_circle = True

file_path = os.path.dirname(os.path.realpath(__file__))
with h5py.File(
    f"{cfg.out_dir}/output_{step:06d}.h5",
    "r",
) as f:
    ni = f["VTKHDF/CellData/ni"][:].reshape(nx + 2 * G, ny + 2 * G)
    Ex = f["VTKHDF/CellData/Ex"][:].reshape(nx + 2 * G, ny + 2 * G)
    phi = f["VTKHDF/CellData/phi"][:].reshape(nx + 2 * G, ny + 2 * G)

dx = Lx / nx
dy = Ly / ny
x = np.arange(dx / 2 - G * dx, Lx + G * dx, dx)
y = np.arange(dy / 2 - G * dy, Ly + G * dy, dy)
X, Y = np.meshgrid(x, y, indexing="ij")

fig, ax = plt.subplots(figsize=(6, 3))
c = ax.contourf(X, Y, ni, cmap="jet", levels=50)
plt.colorbar(c)
plt.title("$n_i$")
if is_include_circle:
    circle = Wedge(
        center=(CENTER_X, 0),
        r=RADIUS,
        theta1=0,
        theta2=180,
        facecolor="white",
        edgecolor="k",
        linewidth=2,
    )
    ax.add_patch(circle)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
plt.tight_layout()
plt.savefig(f"{file_path}/number_density.png")

fig, ax = plt.subplots(figsize=(6, 3))
c = ax.contourf(X, Y, phi, cmap="jet", levels=50)
plt.colorbar(c)
plt.title("$e\\phi/2k_BT_i$")
if is_include_circle:
    circle = Wedge(
        center=(CENTER_X, 0),
        r=RADIUS,
        theta1=0,
        theta2=180,
        facecolor="white",
        edgecolor="k",
        linewidth=2,
    )
    ax.add_patch(circle)
ax.set_xlim(0, Lx)
ax.set_ylim(0, Ly)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
plt.tight_layout()
plt.savefig(f"{file_path}/potential.png")

fig, ax = plt.subplots(figsize=(6, 3))
c = ax.contourf(X, Y, Ex, cmap="jet", levels=50)
plt.colorbar(c)
plt.title("$eE_x/m_ev_{th,e}\\omega_{pe}$")
if is_include_circle:
    circle = Wedge(
        center=(CENTER_X, 0),
        r=RADIUS,
        theta1=0,
        theta2=180,
        facecolor="white",
        edgecolor="k",
        linewidth=2,
    )
    ax.add_patch(circle)
ax.set_xlim(dx / 2, Lx - dx / 2)
ax.set_ylim(dy / 2, Ly - dy / 2)
ax.set_xlabel("$x/L_x$")
ax.set_ylabel("$y/L_x$")
plt.tight_layout()
plt.savefig(f"{file_path}/electric_field.png")

plt.figure()
plt.plot(x, Ex[:, G], "o-", label="$y=0$")
plt.plot(x, Ex[:, -G], "o-", label=f"$y={Ly:g}$")
plt.xlabel("$x/L_x$")
plt.ylabel("$E_x$")
plt.legend()
plt.tight_layout()
plt.savefig(f"{file_path}/electric_field_profiles.png")

plt.figure()
plt.plot(x, phi[:, G], "o-", label="$y=0$")
plt.plot(x, phi[:, -G], "o-", label=f"$y={Ly:g}$")
plt.xlabel("$x/L_x$")
plt.ylabel("$\\phi$")
plt.legend()
plt.tight_layout()
plt.savefig(f"{file_path}/potential_profiles.png")

plt.show()
