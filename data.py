import math

import numpy as np
import matplotlib.pyplot as plt

# Taper parameters — adjust to match your geometry
FIBER_D1_UM  = 8.2    # starting diameter (µm), radius = D1/2
TAPER_ANGLE  = 1.0    # half-angle (degrees)

data = []
with open('results.txt') as f:
    for line in f:
        try:
            vals = list(map(float, line.split()))
            if len(vals) == 3:
                data.append(vals)
        except ValueError:
            pass  # skip header/blank lines

data = np.array(data)
radius, neff_super1, neff_super2 = data[:, 0], data[:, 1], data[:, 2]

# Convert radius (µm) to position along taper (µm): z = (R_start - R) / tan(θ)
radius_um    = radius * 1e6                   # m -> µm
R_start      = radius_um.max()               # use actual starting radius from data
taper_pos_mm = (R_start - radius_um) / math.tan(math.radians(TAPER_ANGLE)) / 1000

plt.scatter(taper_pos_mm, neff_super1, label='supermode 1')
plt.scatter(taper_pos_mm, neff_super2, label='supermode 2')
plt.xlabel('Taper length (mm)')
plt.ylabel('neff')
plt.legend()
plt.title('Supermodes vs taper length')
plt.tight_layout()
plt.show()