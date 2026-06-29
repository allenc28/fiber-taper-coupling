import math

import numpy as np
import matplotlib.pyplot as plt

# Fiber taper parameters
FIBER_D1_UM  = 8.2   # starting diameter (µm)
TAPER_ANGLE  = 1.0   # half-angle (degrees)

# Waveguide taper parameters — must match what was used in lumerical_geometry.py
WG_W1_NM      = 500.0
WG_W2_NM      = 100.0
WG_LENGTH_MM  = 0.04    # wg_length_nm / 1e6  (40 µm)
WG_OVERLAP_MM = 0.03    # --overlap value used when generating geometry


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
wg = read_three_col('waveguide_results.txt')
width_m, neff_Si, neff_Si2 = wg[:, 0], wg[:, 1], wg[:, 2]

width_nm     = width_m * 1e9
wg_pos_frac  = (width_nm - WG_W2_NM) / (WG_W1_NM - WG_W2_NM)  # 0 at W2 tip, 1 at W1

# ── Fiber ──────────────────────────────────────────────────────────────────
fib = read_two_col('fiber_results.txt')
radius, neff_fib = fib[:, 0], fib[:, 1]

radius_um    = radius * 1e6
R_start      = radius_um.max()
fib_pos_mm   = (R_start - radius_um) / math.tan(math.radians(TAPER_ANGLE)) / 1000

# ── Supermodes ─────────────────────────────────────────────────────────────
sup = read_three_col('results.txt')
sup_pos_m, neff_super1, neff_super2 = sup[:, 0], sup[:, 1], sup[:, 2]

sup_pos_mm = sup_pos_m * 1e3   # m → mm

# Align waveguide positions to the same x-axis as the supermodes:
# W2 tip starts at (total_length - overlap), W1 end is at total_length
wg_start_mm = sup_pos_mm.max() - WG_OVERLAP_MM
wg_pos_mm   = wg_start_mm + wg_pos_frac * WG_LENGTH_MM


# ── Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots()

neff_fib_plot    = np.where(neff_fib    == 0, 1.0, neff_fib)
neff_Si_plot     = np.where(neff_Si     == 0, 1.0, neff_Si)
neff_super1_plot = np.where(neff_super1 == 0, 1.0, neff_super1)
neff_super2_plot = np.where(neff_super2 == 0, 1.0, neff_super2)

#ax.scatter(fib_pos_mm, neff_fib_plot,    label='neff fiber',      color='steelblue')
#x.scatter(wg_pos_mm,  neff_Si_plot,     label='neff waveguide',  color='tomato',   marker='s')
ax.scatter(sup_pos_mm, neff_super1_plot, label='supermode 1',     color='purple',   marker='^')
ax.scatter(sup_pos_mm, neff_super2_plot, label='supermode 2',     color='green',   marker='^')

ax.set_xlabel('Distance from taper start (mm)')
ax.set_ylabel('neff')
ax.legend()
ax.set_title('neff along the adiabatic taper')
plt.tight_layout()
plt.show()
