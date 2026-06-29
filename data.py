import numpy as np
import matplotlib.pyplot as plt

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
position, neff_super1, neff_super2 = data[:, 0], data[:, 1], data[:, 2]

position_mm = position * 1e3  # m -> mm

plt.scatter(position_mm, neff_super1, label='supermode 1')
plt.scatter(position_mm, neff_super2, label='supermode 2')
plt.xlabel('Taper length (mm)')
plt.ylabel('neff')
plt.legend()
plt.title('Supermodes vs taper length')
plt.tight_layout()
plt.show()