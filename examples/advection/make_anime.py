import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

import vlasolver as vls
from config import (
    CENTER_X,
    Lx,
    Ly,
    RADIUS,
    animation_dir,
    is_include_circle,
    ny,
    frame_interval,
    start_step,
    total_steps,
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


def load_snapshot(step):
    """Load the snapshot for a given step."""
    try:
        return vls.open(f"{animation_dir}/output_{ny}_{step:04d}.h5")[0]
    except FileNotFoundError:
        return None


first = load_snapshot(start_step)
if first is None:
    raise FileNotFoundError(f"No data found at step {start_step}")

# Set up the figure and subplots
fig, ax = plt.subplots()
data = first["ni"].plot(ax=ax, cmap="jet")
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
ax.set_ylabel("$y/Lx$")
ax.set_xlabel("$x/Lx$")
fig.tight_layout()


def animate(frame):
    """Animation function called for each frame"""
    current_step = start_step + frame * frame_interval
    snapshot = load_snapshot(current_step)
    if snapshot is None:
        return (data,)
    data.set_array(snapshot["ni"].values)
    ax.set_title(f"Density, Step: {current_step}")

    return (data,)


# Calculate number of frames
num_frames = (total_steps - start_step) // frame_interval + 1

# Create animation
anim = animation.FuncAnimation(
    fig, animate, frames=num_frames, interval=100, repeat=True
)

anim.save(f"{animation_dir}/advection.mp4")

plt.show()
