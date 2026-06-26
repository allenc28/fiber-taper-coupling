"""
Check the adiabatic condition along the waveguide taper using two-mode FDE data.

Condition (Burek 2017 / Tiecke 2015):
    |dn_eff/dx| < (2*pi/lambda) * |n_eff,1 - n_eff,2|^2

where:
  n_eff,1, n_eff,2  -- effective indices of the two modes at each width
  x                 -- physical position along the taper (m)
  lambda            -- free-space wavelength (m)
"""

import math

import numpy as np
import matplotlib.pyplot as plt

# ── Parameters ────────────────────────────────────────────────────────────────
WAVELENGTH_M = 1.55e-6   # free-space wavelength (m)

# Waveguide taper geometry — used to convert width → physical position
WG_W1_NM     = 500.0     # wide end (nm)
WG_W2_NM     = 100.0     # narrow tip (nm)
WG_LENGTH_NM = 40000.0   # total taper length (nm)

# ── Load data ─────────────────────────────────────────────────────────────────
data = []
with open('waveguide_results.txt') as f:
    for line in f:
        try:
            vals = list(map(float, line.split()))
            if len(vals) == 3:
                data.append(vals)
        except ValueError:
            pass

data = np.array(data)
width_m, neff_Si1, neff_Si2 = data[:, 0], data[:, 1], data[:, 2]

# Convert width → position along taper (m)
# Linear taper: W2 at x=0, W1 at x=WG_LENGTH
width_nm = width_m * 1e9
pos_nm   = (width_nm - WG_W2_NM) / (WG_W1_NM - WG_W2_NM) * WG_LENGTH_NM
pos_m    = pos_nm * 1e-9
pos_um   = pos_nm * 1e-3

# ── Filter out zero neff points (no valid mode) ───────────────────────────────
valid    = (neff_Si1 >= 1) & (neff_Si2 >= 1)
pos_m_v  = pos_m[valid]
pos_um_v = pos_um[valid]
neff1_v  = neff_Si1[valid]
neff2_v  = neff_Si2[valid]

# ── LHS: |dn_eff/dx| via central differences ─────────────────────────────────
dn_dx = np.abs(np.gradient(neff1_v, pos_m_v))

# ── RHS: adiabatic threshold ─────────────────────────────────────────────────
squared_diff = (neff1_v - neff2_v) ** 2
threshold    = (2 * math.pi / WAVELENGTH_M) * squared_diff

# ── Adiabaticity ratio: LHS/RHS (< 1 means adiabatic) ───────────────────────
ratio = dn_dx / np.where(threshold > 0, threshold, np.nan)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

ax1 = axes[0]
ax1.semilogy(pos_um_v, dn_dx,     label='|dn_eff/dx|  (LHS)', color='steelblue')
ax1.semilogy(pos_um_v, threshold, label='(2π/λ)Δn²  (RHS)',   color='tomato', linestyle='--')
ax1.set_ylabel('Rate / threshold  (m⁻¹)')
ax1.legend()
ax1.set_title('Adiabatic condition check — waveguide taper')
ax1.grid(True, which='both', alpha=0.3)

ax2 = axes[1]
ax2.semilogy(pos_um_v, ratio, color='purple')
ax2.axhline(1.0, color='black', linestyle='--', linewidth=0.8, label='Adiabatic limit')
ax2.fill_between(pos_um_v, ratio, 1.0,
                 where=(ratio > 1), alpha=0.25, color='red',   label='Non-adiabatic')
ax2.fill_between(pos_um_v, ratio, 1.0,
                 where=(ratio < 1), alpha=0.15, color='green', label='Adiabatic')
ax2.set_ylabel('LHS / RHS  (< 1 = adiabatic)')
ax2.set_xlabel('Position along waveguide taper (µm)')
ax2.legend()
ax2.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.show()

# ── Summary ───────────────────────────────────────────────────────────────────
n_nonadiabatic = np.sum(ratio > 1)
print(f"Wavelength      : {WAVELENGTH_M*1e9:.0f} nm")
print(f"Points checked  : {len(ratio)}")
print(f"Non-adiabatic   : {n_nonadiabatic}  ({100*n_nonadiabatic/len(ratio):.1f}%)")
if n_nonadiabatic == 0:
    print("Taper is fully adiabatic across all sampled points.")
else:
    worst_idx = np.argmax(ratio)
    print(f"Worst violation at {pos_um_v[worst_idx]:.2f} µm  (ratio = {ratio.max():.2f})")

# ── Per-point table ───────────────────────────────────────────────────────────
print(f"\n{'Pos(µm)':>8}  {'neff1':>8}  {'neff2':>8}  {'Δn²':>11}  {'|dn/dx|':>11}  {'RHS':>11}  {'Ratio':>7}  Status")
print("-" * 88)
for i in range(len(pos_m_v)):
    # central difference; forward/backward at endpoints
    if i == 0:
        grad_i = abs(neff1_v[1] - neff1_v[0]) / (pos_m_v[1] - pos_m_v[0])
    elif i == len(pos_m_v) - 1:
        grad_i = abs(neff1_v[-1] - neff1_v[-2]) / (pos_m_v[-1] - pos_m_v[-2])
    else:
        grad_i = abs(neff1_v[i+1] - neff1_v[i-1]) / (pos_m_v[i+1] - pos_m_v[i-1])

    dn_sq_i = (neff1_v[i] - neff2_v[i]) ** 2
    rhs_i   = (2 * math.pi / WAVELENGTH_M) * dn_sq_i
    ratio_i = grad_i / rhs_i if rhs_i > 0 else float('inf')
    status  = "OK" if ratio_i < 1 else "FAIL"

    print(f"{pos_um_v[i]:>8.2f}  {neff1_v[i]:>8.5f}  {neff2_v[i]:>8.5f}"
          f"  {dn_sq_i:>11.3e}  {grad_i:>11.3e}  {rhs_i:>11.3e}  {ratio_i:>7.3f}  {status}")
