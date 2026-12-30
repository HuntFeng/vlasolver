import os

import matplotlib.pyplot as plt
import numpy as np

import vlasolver as vls
from config import CENTER_X, Lx, Ly, RADIUS, archive_dir, resolutions

outputs = list(filter(lambda name: name.startswith("output"), os.listdir(archive_dir)))
outputs = sorted(outputs, key=lambda name: int(name.split("_")[1]))
n_range = np.array(resolutions)
errors_ni_0 = np.zeros(n_range.size)
errors_ni_mid = np.zeros(n_range.size)

fig_profile, ax_profile = plt.subplots(2, 1, figsize=(6, 3))
ax_profile[1].set_xlabel("$x/L_x$")
ax_profile[0].set_ylabel("$n_i$ profiles")
ax_profile[1].set_ylabel("$n_i$ profiles")
ax_profile[0].legend([f"n={n}, y=0" for n in n_range])
ax_profile[1].legend([f"n={n}, y=0.25" for n in n_range])
fig_profile.suptitle("Profiles")
for i, n in enumerate(n_range):
    nx = 2 * n
    ny = n
    snapshot = vls.open(f"{archive_dir}/{outputs[i]}")[0]
    ni = snapshot["ni"].structured
    x = np.unique(snapshot.mesh.centers[:, 0])
    y = np.unique(snapshot.mesh.centers[:, 1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    # y=0 (j=0)
    total_step = int(outputs[i].split("_")[2].split(".")[0])
    CFL = 1.0
    dt = CFL * (Lx / nx) / 1.0
    ni_exact = np.exp(-(((X - 0.2 - 0.1 * total_step * dt) / 0.05) ** 2))
    ni_exact[(X - CENTER_X) ** 2 + Y**2 <= RADIUS**2] = 0
    ni_exact[(X > CENTER_X) & (Y <= RADIUS)] = 0

    norm = np.inf
    ni_exact_0 = ni_exact[:, 0]
    errors_ni_0[i] = np.linalg.norm(ni[:, 0] - ni_exact_0, norm)
    ax_profile[0].plot(x, ni[:, 0], "o-")

    # y=0.25 (j=ny//2)
    ni_exact_mid = ni_exact[:, ny // 2]
    errors_ni_mid[i] = np.linalg.norm(ni[:, ny // 2] - ni_exact_mid, norm)
    ax_profile[1].plot(x, ni[:, ny // 2], "s-")

# convergence table
print(f"Convergence at y=0 (norm = {np.inf}):")
print(f"{'N':>5} {'Err_ni':>14} {'Order':>8}")
print("-" * 32)
for i, n in enumerate(n_range):
    if i == 0:
        order_ni = np.nan
    else:
        order_ni = np.log(errors_ni_0[i - 1] / errors_ni_0[i]) / np.log(2)
    print(f"{n:5d} " f"{errors_ni_0[i]:14.2e} {order_ni:8.2f}")

print(f"\nConvergence at y=0.25 (norm = {np.inf}):")
print(f"{'N':>5} {'Err_ni':>14} {'Order':>8}")
print("-" * 32)
for i, n in enumerate(n_range):
    if i == 0:
        order_ni = np.nan
    else:
        order_ni = np.log(errors_ni_mid[i - 1] / errors_ni_mid[i]) / np.log(2)
    print(f"{n:5d} " f"{errors_ni_mid[i]:14.2e} {order_ni:8.2f}")

plt.figure()
line_0 = plt.loglog(1 / n_range, errors_ni_0, "o-", label="ni, y=0")
line_mid = plt.loglog(1 / n_range, errors_ni_mid, "s-", label="ni, y=0.25")
plt.loglog(
    1 / n_range,
    errors_ni_mid[1] * n_range[1] ** 3 / n_range**3,
    "--",
    label="$O(h^3)$",
    color=line_mid[0].get_color(),
)
plt.loglog(
    1 / n_range,
    errors_ni_0[1] * n_range[1] ** 2 / n_range**2,
    "--",
    label="$O(h^2)$",
    color=line_0[0].get_color(),
)
plt.xlabel("h")
plt.ylabel("err")
plt.xlim(1 / 2**9, 1 / 2**3)
plt.legend()
plt.title("Convergence of $n_i$")
plt.show()
