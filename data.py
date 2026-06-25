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
radius, neff_Si, neff_fib = data[:, 0], data[:, 1], data[:, 2]

# Convert radius (µm) to position along taper (µm): z = (R_start - R) / tan(θ)
R_start    = FIBER_D1_UM / 2
taper_pos  = (R_start - radius) / math.tan(math.radians(TAPER_ANGLE))
taper_pos_mm = taper_pos / 1000

plt.scatter(taper_pos_mm, neff_Si, label='neff_Si')
plt.scatter(taper_pos_mm, neff_fib, label='neff_fib')
plt.xlabel('Taper length (mm)')
plt.ylabel('neff')
plt.legend()
plt.title('neff vs taper length')
plt.tight_layout()
plt.show()