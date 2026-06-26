import math

import numpy as np
import matplotlib.pyplot as plt

# Taper parameters — adjust to match your geometry
FIBER_D1_UM = 8.2   # starting diameter (µm), radius = D1/2
TAPER_ANGLE = 1.0   # half-angle (degrees)

data = []
with open('fiber_results.txt') as f:
    for line in f:
        try:
            vals = list(map(float, line.split()))
            if len(vals) == 2:
                data.append(vals)
        except ValueError:
            pass



data = np.array(data)
radius, neff_fib = data[:, 0], data[:, 1]

radius_um    = radius * 1e6                      # m -> µm
R_start      = radius_um.max()                   # use actual starting radius from data
taper_pos_mm = (R_start - radius_um) / math.tan(math.radians(TAPER_ANGLE)) / 1000

plt.scatter(taper_pos_mm, neff_fib, label='neff_fib')
plt.xlabel('Taper length (mm)')
plt.ylabel('neff')
plt.legend()
plt.title('Fiber neff vs taper length')
plt.tight_layout()
plt.show()
