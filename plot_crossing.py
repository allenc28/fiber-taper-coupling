import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

FIBER_TAPER_ANGLE = 1.0  # half-angle (degrees)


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


# ── Load data ─────────────────────────────────────────────────────────────────
fib       = read_results('fiber_results.txt')
radius_um = fib[2][:, 0] * 1e6
neff_fib  = fib[2][:, 5]
R_start   = radius_um.max()
fib_pos_mm = (R_start - radius_um) / math.tan(math.radians(FIBER_TAPER_ANGLE)) / 1000

wg      = read_results('waveguide_results.txt')
neff_wg = wg[1][:, 5]

sup         = read_results('results.txt')
wg_pos_base = sup[1][:, 0] * 1e3   # m → mm


# ── Crossing point ────────────────────────────────────────────────────────────
def find_crossing(fib_pos, fib_neff, wg_pos, wg_neff):
    x_min = max(fib_pos.min(), wg_pos.min())
    x_max = min(fib_pos.max(), wg_pos.max())
    if x_min >= x_max:
        return None, None
    x_grid   = np.linspace(x_min, x_max, 2000)
    sort_idx = np.argsort(wg_pos)
    fib_i    = np.interp(x_grid, fib_pos, fib_neff)
    wg_i     = np.interp(x_grid, wg_pos[sort_idx], wg_neff[sort_idx])
    idx      = np.argmin(np.abs(fib_i - wg_i))
    return x_grid[idx], (fib_i[idx] + wg_i[idx]) / 2


# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
plt.subplots_adjust(bottom=0.30)

fib_line, = ax.plot(fib_pos_mm, neff_fib, 'o-', color='steelblue', label='neff fiber')

scale_init  = 1.0
offset_init = 0.0
wg_pos_init = scale_init * wg_pos_base + offset_init
wg_line, = ax.plot(wg_pos_init, neff_wg, 's-', color='tomato', label='neff waveguide')

cx, cy = find_crossing(fib_pos_mm, neff_fib, wg_pos_init, neff_wg)
cross_marker, = ax.plot(
    [cx] if cx is not None else [],
    [cy] if cy is not None else [],
    'k*', markersize=14, label='crossing point', zorder=5,
)
cross_text = ax.text(
    0.02, 0.97, f'crossing: {cx:.4f} mm' if cx is not None else 'no crossing',
    transform=ax.transAxes, va='top', fontsize=9,
)

ax.set_xlabel('Distance along taper (mm)')
ax.set_ylabel('neff')
ax.legend()
ax.set_title('neff curves — control waveguide overlap via linear transform')
ax.grid(True, alpha=0.3)

# ── Sliders ───────────────────────────────────────────────────────────────────
ax_scale  = plt.axes([0.15, 0.17, 0.70, 0.03])
ax_offset = plt.axes([0.15, 0.10, 0.70, 0.03])

slider_scale  = Slider(ax_scale,  'WG x-scale',       0.1, 5.0,  valinit=scale_init,  valstep=0.01)
slider_offset = Slider(ax_offset, 'WG x-offset (mm)', -0.5, 0.5, valinit=offset_init, valstep=0.001)


def update(_):
    wg_pos = slider_scale.val * wg_pos_base + slider_offset.val
    wg_line.set_xdata(wg_pos)
    cx, cy = find_crossing(fib_pos_mm, neff_fib, wg_pos, neff_wg)
    if cx is not None:
        cross_marker.set_xdata([cx])
        cross_marker.set_ydata([cy])
        cross_text.set_text(f'crossing: {cx:.4f} mm')
    else:
        cross_marker.set_xdata([])
        cross_marker.set_ydata([])
        cross_text.set_text('no crossing in overlap region')
    fig.canvas.draw_idle()


slider_scale.on_changed(update)
slider_offset.on_changed(update)

plt.show()
