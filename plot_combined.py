import math

import numpy as np
import matplotlib.pyplot as plt

# Fiber taper parameters
FIBER_D1_UM  = 8.2   # starting diameter (µm)
TAPER_ANGLE  = 1.0   # half-angle (degrees)

# Waveguide taper parameters
WG_W1_NM     = 500.0
WG_W2_NM     = 10.0
WG_LENGTH_NM = 40000.0


def read_two_col(filename):
    rows = []
    with open(filename) as f:
        for line in f:
            try:
                vals = list(map(float, line.split()))
                if len(vals) == 2:
                    rows.append(vals)
            except ValueError:
                pass
    return np.array(rows)


def read_three_col(filename):
    rows = []
    with open(filename) as f:
        for line in f:
            try:
                vals = list(map(float, line.split()))
                if len(vals) == 3:
                    rows.append(vals)
            except ValueError:
                pass
    return np.array(rows)


# ── Waveguide ──────────────────────────────────────────────────────────────
wg = read_two_col('waveguide_results.txt')
width_m, neff_Si = wg[:, 0], wg[:, 1]

width_nm     = width_m * 1e9
wg_pos_frac  = (width_nm - WG_W2_NM) / (WG_W1_NM - WG_W2_NM)  # 0 at tip, 1 at full width

# ── Fiber ──────────────────────────────────────────────────────────────────
fib = read_two_col('fiber_results.txt')
radius, neff_fib = fib[:, 0], fib[:, 1]

radius_um    = radius * 1e6                      # m -> µm
R_start      = radius_um.max()                   # use actual starting radius from data
fib_pos_mm   = (R_start - radius_um) / math.tan(math.radians(TAPER_ANGLE)) / 1000

# Scale waveguide positions so its end aligns with the fiber taper end
wg_pos_mm    = wg_pos_frac * fib_pos_mm.max()

# ── Supermodes ─────────────────────────────────────────────────────────────
sup = read_three_col('results.txt')
sup_radius, neff_super1, neff_super2 = sup[:, 0], sup[:, 1], sup[:, 2]

sup_radius_um = sup_radius * 1e6
sup_R_start   = sup_radius_um.max()
sup_pos_mm    = (sup_R_start - sup_radius_um) / math.tan(math.radians(TAPER_ANGLE)) / 1000


# ── Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots()

neff_fib_plot    = np.where(neff_fib    == 0, 1.0, neff_fib)
neff_Si_plot     = np.where(neff_Si     == 0, 1.0, neff_Si)
neff_super1_plot = np.where(neff_super1 == 0, 1.0, neff_super1)
neff_super2_plot = np.where(neff_super2 == 0, 1.0, neff_super2)

ax.scatter(fib_pos_mm, neff_fib_plot,    label='neff fiber',      color='steelblue')
ax.scatter(wg_pos_mm,  neff_Si_plot,     label='neff waveguide',  color='tomato',   marker='s')
ax.scatter(sup_pos_mm, neff_super1_plot, label='supermode 1',     color='purple',   marker='^')
ax.scatter(sup_pos_mm, neff_super2_plot, label='supermode 2',     color='green',   marker='^')

ax.set_xlabel('Distance from taper start (mm)')
ax.set_ylabel('neff')
ax.legend()
ax.set_title('neff along the adiabatic taper')
plt.tight_layout()
plt.show()
