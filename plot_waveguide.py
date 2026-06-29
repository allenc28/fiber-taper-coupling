import numpy as np
import matplotlib.pyplot as plt

WG_W1_NM     = 500.0
WG_W2_NM     = 270.0
WG_LENGTH_NM = 20000.0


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


wg       = read_results('waveguide_results.txt')
width_m  = wg[1][:, 0]
neff_Si1 = wg[1][:, 5]
neff_Si2 = wg[2][:, 5]

width_nm         = width_m * 1e9
dist_from_tip_nm = (width_nm - WG_W2_NM) / (WG_W1_NM - WG_W2_NM) * WG_LENGTH_NM
dist_from_tip_mm = dist_from_tip_nm / 1e6

plt.scatter(dist_from_tip_mm, neff_Si1, label='neff mode 1')
plt.scatter(dist_from_tip_mm, neff_Si2, label='neff mode 2')
plt.xlabel('Distance from waveguide tip (mm)')
plt.ylabel('neff')
plt.legend()
plt.title('Waveguide neff vs taper length')
plt.tight_layout()
plt.show()
