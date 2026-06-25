import math

import numpy as np
import matplotlib.pyplot as plt

# Fiber taper parameters
FIBER_D1_UM  = 8.2   # starting diameter (µm)
TAPER_ANGLE  = 1.0   # half-angle (degrees)

# Waveguide taper parameters
WG_W1_NM     = 500.0
WG_W2_NM     = 10.0
WG_LENGTH_NM = 20000.0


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


# ── Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots()

ax.scatter(fib_pos_mm, neff_fib, label='neff fiber',     color='steelblue')
ax.scatter(wg_pos_mm,  neff_Si,  label='neff waveguide', color='tomato', marker='s')

ax.set_xlabel('Distance from taper start (mm)')
ax.set_ylabel('neff')
ax.legend()
ax.set_title('Fiber and waveguide neff along the adiabatic taper')
plt.tight_layout()
plt.show()
