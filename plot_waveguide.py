import math

import numpy as np
import matplotlib.pyplot as plt

# Waveguide taper parameters — adjust to match your geometry
WG_W1_NM    = 500.0   # starting width (nm)
WG_W2_NM    = 100.0   # tip width (nm)
WG_LENGTH_NM = 20000.0  # taper length (nm)

data = []
with open('waveguide_results.txt') as f:
    for line in f:
        try:
            vals = list(map(float, line.split()))
            if len(vals) == 2:
                data.append(vals)
        except ValueError:
            pass

data = np.array(data)
width_m, neff_Si = data[:, 0], data[:, 1]

# Convert width (m) to distance from the waveguide tip (W2 end)
# dist_from_tip = (W - W2) / (W1 - W2) * taper_length
width_nm      = width_m * 1e9
dist_from_tip_nm = (width_nm - WG_W2_NM) / (WG_W1_NM - WG_W2_NM) * WG_LENGTH_NM
dist_from_tip_mm = dist_from_tip_nm / 1e6

plt.scatter(dist_from_tip_mm, neff_Si, label='neff_Si')
plt.xlabel('Distance from waveguide tip (mm)')
plt.ylabel('neff')
plt.legend()
plt.title('Waveguide neff vs taper length')
plt.tight_layout()
plt.show()
