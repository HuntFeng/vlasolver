import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

import vlasolver as vls
from config import (
    CENTER_X,
    Lx,
    Ly,
    RADIUS,
    archive_dir,
    is_include_circle,
    ny,
    plot_step,
)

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

snapshot = vls.open(f"{archive_dir}/output_{ny}_{plot_step}.h5")[0]
ni_field = snapshot["ni"]
ni = ni_field.structured
x = np.unique(snapshot.mesh.centers[:, 0])
y = np.unique(snapshot.mesh.centers[:, 1])

fig, ax = plt.subplots(figsize=(6, 3))
artist = ni_field.plot(ax=ax, cmap="jet")
fig.colorbar(artist, ax=ax)
ax.set_title("$n$")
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
fig.tight_layout()

plt.figure()
plt.plot(x, ni[:, 0], "-", label="$y=0$")
plt.plot(x, ni[:, ny // 2], "-", label="$y=0.25$")
plt.xlabel("$x/L_x$")
plt.ylabel("$n$")
plt.legend()
plt.show()
