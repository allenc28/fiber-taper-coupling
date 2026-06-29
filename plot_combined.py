import math

import numpy as np
import matplotlib.pyplot as plt

TAPER_ANGLE = 1.0   # fiber taper half-angle (degrees)
WG_W1_NM    = 500.0
WG_W2_NM    = 270.0


def read_results(filename):
    import re
    from collections import Counter
    rows = []
    with open(filename) as f:
        for line in f:
            # Strip Lumerical complex notation: "1.234+0i" → "1.234"
            line = re.sub(r'([0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?)[+-][0-9]*\.?[0-9]*(?:[eE][+-]?[0-9]+)?i\b', r'\1', line)
            try:
                vals = list(map(float, line.split()))
                if vals:
                    rows.append(vals)
            except ValueError:
                pass
    if not rows:
        return {}
    # Use most common ncols among rows with >= 7 cols to skip 2-col vector continuation lines
    data_rows = [r for r in rows if len(r) >= 7]
    if not data_rows:
        data_rows = rows
    ncols = Counter(len(r) for r in data_rows).most_common(1)[0][0]
    data = np.array([r for r in rows if len(r) == ncols])

    if ncols >= 11:  # 11 = malformed (ng complex, wg fracs as vectors); 13 = clean
        modes = {}
        for m in np.unique(data[:, 1]).astype(int):
            modes[m] = data[data[:, 1] == m]
        return modes
    elif ncols == 3:
        def pad(param, neff):
            out = np.zeros((len(param), 13))
            out[:, 0] = param
            out[:, 5] = neff
            return out
        return {1: pad(data[:, 0], data[:, 1]),
                2: pad(data[:, 0], data[:, 2])}
    elif ncols == 2:
        out = np.zeros((data.shape[0], 13))
        out[:, 0] = data[:, 0]
        out[:, 5] = data[:, 1]
        return {2: out}
    else:
        raise ValueError(f"Unexpected column count {ncols} in {filename}")


# ── Waveguide ──────────────────────────────────────────────────────────────
wg      = read_results('waveguide_results.txt')
width_m = wg[1][:, 0]
neff_Si  = wg[1][:, 5]   # mode 1 neff
neff_Si2 = wg[2][:, 5]   # mode 2 neff

width_nm    = width_m * 1e9
wg_pos_frac = (width_nm - WG_W2_NM) / (WG_W1_NM - WG_W2_NM)

# ── Fiber ──────────────────────────────────────────────────────────────────
fib      = read_results('fiber_results.txt')
radius   = fib[2][:, 0]
neff_fib = fib[2][:, 5]

radius_um  = radius * 1e6
R_start    = radius_um.max()
fib_pos_mm = (R_start - radius_um) / math.tan(math.radians(TAPER_ANGLE)) / 1000

# ── Supermodes ─────────────────────────────────────────────────────────────
sup         = read_results('results.txt')
sup_pos_m   = sup[1][:, 0]
neff_super1 = sup[1][:, 5]
neff_super3 = sup[3][:, 5]

sup_pos_mm = sup_pos_m * 1e3

# 1-to-1 mapping: waveguide co-tapers over the same positions as supermodes
wg_pos_mm = sup_pos_mm

# ── Plot ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots()

ax.scatter(fib_pos_mm, np.where(neff_fib    == 0, 1.0, neff_fib),    label='neff fiber',     color='steelblue')
ax.scatter(wg_pos_mm,  np.where(neff_Si     == 0, 1.0, neff_Si),     label='neff waveguide', color='tomato',  marker='s')
ax.scatter(sup_pos_mm, np.where(neff_super1 == 0, 1.0, neff_super1), label='supermode 1',    color='purple',  marker='^')
ax.scatter(sup_pos_mm, np.where(neff_super3 == 0, 1.0, neff_super3), label='supermode 3',    color='green',   marker='^')

ax.set_xlabel('Distance from taper start (mm)')
ax.set_ylabel('neff')
ax.legend()
ax.set_title('neff along the adiabatic taper')
plt.tight_layout()
plt.show()
