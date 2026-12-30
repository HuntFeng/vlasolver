import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_bvp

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
ny = cfg.ny
step = cfg.total_steps
Tr = cfg.Ti / cfg.Te
Lx, Ly = 1.0, 1.0  # normalized coordinates
nvx, nvy = cfg.nvx, cfg.nvy
mr = cfg.mi / cfg.me
vr = cfg.v_th_i / cfg.v_th_e
u0 = cfg.u0
phi_w = cfg.phi_w

file_path = os.path.dirname(os.path.realpath(__file__))
snapshot = vls.open(f"{cfg.out_dir}/output_{step:06d}.h5")[0]
ni_field = snapshot["ni"]
ne_field = snapshot["ne"]
phi_field = snapshot["phi"]
ni = ni_field.structured
ne = ne_field.structured
phi = phi_field.structured
fi = snapshot["fi"].structured
fe = snapshot["fe"].structured

x = np.unique(snapshot.mesh.centers[:, 0])
y = np.unique(snapshot.mesh.centers[:, 1])

# Velocity centers in thermal units, interior bins only.
velocity_e = vls.VelocityGrid(n=(nvx, nvy), origin=tuple(cfg.electron_origin),
                              size=tuple(cfg.electron_size))
velocity_i = vls.VelocityGrid(n=(nvx, nvy), origin=tuple(cfg.ion_origin),
                              size=tuple(cfg.ion_size))
vx_e, vy_e = velocity_e.centers()
vy_e = vy_e.ravel()
vx_i, vy_i = velocity_i.centers()
vy_i = vy_i.ravel() * vr

n_ea = np.zeros(ne.shape[1])
n_ia = np.zeros(ne.shape[1])
f_ea = np.zeros((fi.shape[1], fi.shape[3]))
f_ia = np.zeros((fi.shape[1], fi.shape[3]))
phi_a = phi.copy()
cx = phi.shape[0] // 2
for j in range(ne.shape[1]):
    v_ce = np.sqrt(2 * (phi_a[cx, j] - phi_w))
    for jv, vy_val in enumerate(vy_e):
        if vy_val <= v_ce:
            f_ea[j, jv] = np.exp(-(vy_val**2) / 2 + phi_a[cx, j]) / np.sqrt(2 * np.pi)

    v_ci = -np.sqrt(2 * np.abs(phi_a[cx, j]) / mr)
    for jv, vy_val in enumerate(vy_i):
        if vy_val <= v_ci:
            f_ia[j, jv] = (
                np.exp(-((np.sqrt(vy_val**2 - v_ci**2) - u0) ** 2) / (2 * vr**2))
                / np.sqrt(2 * np.pi)
                / vr
            )

n_ea = np.exp(phi_a.mean(axis=0))
n_ia = 1.0 / np.sqrt(1 - 2 * phi_a.mean(axis=0))

# === 1D potential and density ===
theoretical_potential = phi_w / (2 * Tr)
wall_potential = phi[cx, 0] / (2 * Tr)
print(
    f"theoretical wall potential {theoretical_potential}"
)
print(f"simulation wall potential {wall_potential}")

# === Analytical sheath potential ===
# Collisionless Bohm sheath solved as a boundary-value problem in normalized
# units: phi in Te/e, lengths in Debye lengths, n0 = 1. Boltzmann electrons
# (n_e = exp(phi)) and cold Bohm ions (n_i = 1 / sqrt(1 - 2*phi)) give Poisson's
# equation
#     d^2 phi / dy^2 = n_e - n_i = exp(phi) - 1/sqrt(1 - 2*phi),
# with phi = phi_w at the wall and phi = 0 in the bulk.
Ly_debye = cfg.Ly  # domain length in Debye lengths
y_wall = 0.0  # wall surface where the sheath begins (normalized to Ly)
L_sheath = (1 - y_wall) * Ly_debye  # wall-to-bulk distance in Debye lengths


def sheath_ode(s, y):
    phi = y[0]
    ne = np.exp(phi)  # Boltzmann electrons
    arg = np.maximum(1.0 - 2.0 * phi, 1e-12)
    ni = 1.0 / np.sqrt(arg)  # cold Bohm ions
    d2phi = ne - ni  # normalized Poisson (Debye lengths, Te/e)
    return np.vstack((y[1], d2phi))


def bc(ya, yb):
    return np.array([
        ya[0] - phi_w,  # wall potential
        yb[0],  # bulk (plasma) potential = 0
    ])


s_mesh = np.linspace(0.0, L_sheath, 400)
phi_guess = phi_w * np.exp(-s_mesh / (L_sheath / 10))
y_guess = np.vstack((phi_guess, np.gradient(phi_guess, s_mesh)))

sol = solve_bvp(sheath_ode, bc, s_mesh, y_guess, max_nodes=10000)
if not sol.success:
    print(sol.message)

s_plot = np.linspace(0.0, L_sheath, 1000)
y_analytic = y_wall + s_plot / Ly_debye
phi_bvp = sol.sol(s_plot)[0]  # analytical potential in Te/e
phi_analytic = phi_bvp / (2 * Tr)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
phi_norm = phi.mean(axis=0) / (2 * Tr)
plt.plot(y, phi_norm, label="$\\phi$")
plt.plot(y_analytic, phi_analytic, "-", color="red", label="$\\phi$ (analytic)")
plt.ylim(wall_potential*1.1, 1)
plt.xlim(0, 1)
plt.legend()
plt.ylabel("$e\\phi/2k_BT_i$")
plt.xlabel("$y/L_y$")
plt.subplot(1, 2, 2)
plt.plot(y, ne.mean(axis=0), label="$n_e$")
plt.plot(y, ni.mean(axis=0), label="$n_i$")
plt.plot(y[::3], n_ea[::3], "o", alpha=0.5, label="$n_{ea}$")
plt.plot(y[::3], n_ia[::3], "^", alpha=0.5, label="$n_{ia}$")
plt.xlim(0, 1)
plt.legend()
plt.xlabel("$y/L_y$")
plt.ylabel("$n/n_0$")
plt.tight_layout()
plt.savefig(f"{file_path}/potential_and_density.png")

plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
VY_e, Y = np.meshgrid(vy_e, y)
plt.contourf(
    Y,
    VY_e,
    fe.sum(axis=2)[fe.shape[0] // 2, :, :] * velocity_e.widths[0],
    cmap="jet",
    levels=50,
    vmin=0,
)
plt.yticks(np.arange(-5, 6, 2))
plt.ylabel("$v_y/v_{th,e}$")
plt.xlabel("$y/L_y$")
plt.title("$f_e$")
plt.xlim(0, Ly)
plt.ylim(cfg.electron_origin[1], cfg.electron_origin[1] + cfg.electron_size[1])

plt.subplot(2, 2, 3)
plt.contourf(
    Y,
    VY_e,
    f_ea,
    cmap="jet",
    levels=50,
    vmin=0,
)
plt.yticks(np.arange(-5, 6, 2))
plt.ylabel("$v_y/v_{th,e}$")
plt.xlabel("$y/L_y$")
plt.title("$f_{ea}$")
plt.xlim(0, Ly)
plt.ylim(cfg.electron_origin[1], cfg.electron_origin[1] + cfg.electron_size[1])

plt.subplot(2, 2, 2)
VY_i, Y = np.meshgrid(vy_i, y)
plt.contourf(
    Y,
    VY_i,
    fi[fi.shape[0] // 2, :, fi.shape[2] // 2, :],
    cmap="jet",
    levels=50,
    vmin=0,
)
plt.ylim(cfg.ion_origin[1] * vr, (cfg.ion_origin[1] + cfg.ion_size[1]) * vr)
plt.xlabel("$y/L_y$")
plt.ylabel("$v_y/v_{th,i}$")
plt.title("$f_i$")
plt.xlim(0, Ly)

plt.subplot(2, 2, 4)
plt.contourf(
    Y,
    VY_i,
    f_ia,
    cmap="jet",
    levels=50,
    vmin=0,
)
plt.ylim(cfg.ion_origin[1] * vr, (cfg.ion_origin[1] + cfg.ion_size[1]) * vr)
plt.xlabel("$y/L_y$")
plt.ylabel("$v_y/v_{th,i}$")
plt.title("$f_{ia}$")
plt.xlim(0, Ly)

plt.tight_layout()
plt.savefig(f"{file_path}/distribution.png")

X, Y = np.meshgrid(x, y, indexing="ij")

plt.figure()
artist = ne_field.plot(ax=plt.gca(), cmap="jet", vmin=0, vmax=float(ne.max()))
plt.colorbar(artist)
plt.gca().contour(X, Y, ne, levels=20, colors="black", linestyles="solid")
plt.xlim(0, Lx)
plt.ylim(0, Ly)
plt.xlabel("$x$")
plt.ylabel("$y$")
plt.title("$n_e$")
plt.savefig(f"{file_path}/number_density_electron.png")

plt.figure()
artist = ni_field.plot(ax=plt.gca(), cmap="jet", vmin=0, vmax=float(ni.max()))
plt.colorbar(artist)
plt.gca().contour(X, Y, ni, levels=20, colors="black", linestyles="solid")
plt.xlim(0, Lx)
plt.ylim(0, Ly)
plt.xlabel("$x$")
plt.ylabel("$y$")
plt.title("$n_i$")
plt.savefig(f"{file_path}/number_density_ion.png")

plt.figure()
plt.contourf(
    X,
    Y,
    ni - ne,
    cmap="jet",
    levels=20,
    vmin=0,
)
plt.colorbar()
plt.contour(X, Y, ni - ne, levels=20, colors="black", linestyles="solid")
plt.xlabel("$x$")
plt.ylabel("$y$")
plt.title("$\\rho$")
plt.xlim(0, Lx)
plt.ylim(0, Ly)
plt.savefig(f"{file_path}/charge_density.png")

plt.figure()
plt.contourf(X, Y, phi / (2 * Tr), levels=20, cmap="jet")
plt.colorbar()
plt.contour(X, Y, phi / (2 * Tr), levels=20, colors="black", linestyles="solid")
plt.xlim(0, Lx)
plt.ylim(0, Ly)
plt.xlabel("$x$")
plt.ylabel("$y$")
plt.title("$e\\phi/2k_BT_i$")
plt.savefig(f"{file_path}/potential.png")

plt.show()
