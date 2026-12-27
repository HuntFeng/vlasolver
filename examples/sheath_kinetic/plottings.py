from dataclasses import asdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_bvp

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
path = Path(cfg.out_dir) / f"output_{cfg.total_steps:0{cfg.digits}d}.h5"
with h5py.File(path, "r") as f:
    for key, expected in asdict(cfg).items():
        actual = f.attrs.get(key)
        if actual != expected:
            raise ValueError(f"{path}: expected {key}={expected!r}, found {actual!r}")
    shape = (cfg.nx + 2 * cfg.ngc, cfg.ny + 2 * cfg.ngc)
    phi = f["VTKHDF/CellData/phi"][:].reshape(shape)

# Cell centers in units of the domain length, including ghosts.
y = (np.arange(shape[1]) - cfg.ngc + 0.5) / cfg.ny
Tr = cfg.Ti / cfg.Te
theoretical_potential = cfg.phi_w / (2 * Tr)
wall_potential = phi[cfg.ngc + cfg.nx // 2, cfg.ngc] / (2 * Tr)
print(f"theoretical wall potential {theoretical_potential}")
print(f"simulation wall potential {wall_potential}")

# === Analytical sheath potential ===
# Collisionless Bohm sheath solved as a boundary-value problem in normalized
# units: phi in Te/e, lengths in Debye lengths, n0 = 1. Boltzmann electrons
# (n_e = exp(phi)) and cold Bohm ions (n_i = 1 / sqrt(1 - 2*phi)) give Poisson's
# equation
#     d^2 phi / dy^2 = n_e - n_i = exp(phi) - 1/sqrt(1 - 2*phi),
# with phi = phi_w at the wall and phi = 0 in the bulk.
y_wall = cfg.y_wall / cfg.Ly
phi_w = cfg.phi_w
L_sheath = cfg.Ly - cfg.y_wall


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
y_analytic = y_wall + s_plot / cfg.Ly
phi_analytic = sol.sol(s_plot)[0] / (2 * Tr)
plt.figure(figsize=(12, 5))
phi_norm = phi.mean(axis=0) / (2 * Tr)
plt.plot(y, phi_norm, "o", label="$\\phi$ (sim)")
plt.plot(y_analytic, phi_analytic, "-", color="red", label="$\\phi$ (analytic)")
plt.ylim(wall_potential * 1.1, 1)
plt.axvline(y_wall, color="black", linestyle="--")
plt.xlim(0, 1)
plt.legend()
plt.ylabel("$e\\phi/2k_BT_i$")
plt.xlabel("$y/L_y$")
plt.savefig(path.with_name("potential.png"))

plt.show()
