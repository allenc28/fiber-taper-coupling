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
radius, neff_Si, neff_fib = data[:, 0], data[:, 1], data[:, 2]

plt.scatter(radius, neff_Si, label='neff_Si')
plt.scatter(radius, neff_fib, label='neff_fib', linestyle='--')
plt.xlabel('radius')
plt.ylabel('neff')
plt.legend()
plt.title('neff vs radius')
plt.tight_layout()
plt.show()