"""
Generate Lumerical test-point geometries for fiber-taper / inverse-waveguide-taper coupling.

Coordinate convention (matches Lumerical default):
  x : propagation direction
  y : waveguide width axis
  z : vertical (height) axis

  Fiber      : circular, centered at (y=0, z=0), radius R
  Waveguide  : rectangular width x height, centered at (y=0, z = R + height/2)
               so the bottom face just touches the top of the fiber.

Both tapers are sampled at N evenly-spaced fractional positions across their
respective full lengths, then paired by index to form N test configurations.
"""

import argparse
import csv
import math
import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from taper_calc import sample_diameters
from waveguide_taper import calculate_taper as wg_calculate_taper, sample_widths, HEIGHT_NM


def generate_geometries(
    fiber_angle_deg: float,
    fiber_D1_um: float,
    fiber_D2_um: float,
    wg_W1_nm: float,
    wg_W2_nm: float,
    wg_angle_deg: float,
    wg_length_nm: float,
    n_points: int,
    overlap_mm: float = None,
):
    """
    Returns a list of dicts, one per test point:
      fiber_radius_nm, wg_width_nm, wg_height_nm, wg_z_center_nm

    overlap_mm controls where the waveguide tip (W2) appears relative to the
    fiber tip.  The waveguide has its own length (wg_length_nm); if that length
    exceeds the overlap, the waveguide extends past the fiber tip with the fiber
    disabled (radius = 0) until the waveguide reaches W1.
    None (default) = waveguide spans the entire fiber taper length.
    """
    # Fiber geometry
    fiber_positions_um, fiber_diameters_um = sample_diameters(fiber_angle_deg, fiber_D1_um, fiber_D2_um, n_points)
    fiber_length_mm = fiber_positions_um[-1] / 1000

    if overlap_mm is None:
        # Waveguide transitions over the full fiber taper length.
        wg_length, _ = wg_calculate_taper(wg_W1_nm, wg_W2_nm, wg_angle_deg, wg_length_nm)
        _, wg_widths_nm = sample_widths(wg_W1_nm, wg_W2_nm, wg_length, n_points)
        wg_widths_nm = list(reversed(wg_widths_nm))
        positions_um = list(fiber_positions_um)
        fiber_radii_nm = [d * 1000 / 2 for d in fiber_diameters_um]
    else:
        # Waveguide tip (W2) appears overlap_mm before the fiber tip and
        # transitions over wg_length_nm.  If wg_length > overlap, the waveguide
        # continues past the fiber tip (fiber disabled) until it reaches W1.
        wg_total_length_mm = wg_length_nm / 1e6 if wg_length_nm else overlap_mm
        wg_start_mm = fiber_length_mm - overlap_mm
        wg_end_mm   = wg_start_mm + wg_total_length_mm
        total_range_mm = max(fiber_length_mm, wg_end_mm)

        positions_mm = list(np.linspace(0, total_range_mm, n_points))
        positions_um = [p * 1000 for p in positions_mm]

        # Fiber: linear cone, disabled beyond fiber tip
        tan_angle = math.tan(math.radians(fiber_angle_deg))
        fiber_radii_nm = []
        for pos_mm in positions_mm:
            R_um = fiber_D1_um / 2 - pos_mm * 1000 * tan_angle
            fiber_radii_nm.append(R_um * 1000 if 0 < R_um and pos_mm < fiber_length_mm else 0.0)

        # Waveguide: absent before wg_start, linear W2→W1, held at W1 after wg_end
        wg_widths_nm = []
        for pos_mm in positions_mm:
            if pos_mm <= wg_start_mm:
                wg_widths_nm.append(0.0)
            elif pos_mm >= wg_end_mm:
                wg_widths_nm.append(wg_W1_nm)
            else:
                frac = (pos_mm - wg_start_mm) / wg_total_length_mm
                wg_widths_nm.append(wg_W2_nm + frac * (wg_W1_nm - wg_W2_nm))

    configs = []
    for pos_um, r, w in zip(positions_um, fiber_radii_nm, wg_widths_nm):
        z_center = (r + HEIGHT_NM / 2) if r > 0 else HEIGHT_NM / 2
        configs.append({
            "position_um": pos_um,
            "fiber_radius_nm": r,
            "wg_width_nm": w,
            "wg_height_nm": HEIGHT_NM,
            "wg_z_center_nm": z_center,
        })
    return configs


def visualize_geometry(configs):
    """
    Side-view schematic of the coupling geometry, like a paper figure:
      Top panel   : fiber (blue wedge) and waveguide (red strip) as seen from the side.
      Bottom panel: fiber radius and waveguide width vs. position (dimension profiles).
    """
    pos_um    = [c["position_um"]     for c in configs]
    r_nm      = [c["fiber_radius_nm"] for c in configs]
    wg_w_nm   = [c["wg_width_nm"]     for c in configs]
    wg_h_nm   = [c["wg_height_nm"]    for c in configs]

    # Convert to µm for plotting
    r_um   = [v / 1000 for v in r_nm]
    wg_h   = [v / 1000 for v in wg_h_nm]   # constant 0.22 µm
    wg_present = [w > 0 for w in wg_w_nm]

    fig, (ax_side, ax_prof) = plt.subplots(2, 1, figsize=(14, 6), height_ratios=[2, 1])

    # ── top: side view ───────────────────────────────────────────────────────
    # Fiber: upper half of cone (y = 0 to +radius), mirror below for symmetry
    ax_side.fill_between(pos_um,  r_um, [0] * len(r_um),
                         color="steelblue", alpha=0.75, label="Optical fiber taper")
    ax_side.fill_between(pos_um, [-v for v in r_um], [0] * len(r_um),
                         color="steelblue", alpha=0.75)

    # Waveguide: thin slab touching bottom of fiber; extend below fiber surface
    wg_top = [-v for v in r_um]           # top of waveguide = bottom of fiber
    wg_bot = [-(v + h) for v, h in zip(r_um, wg_h)]
    ax_side.fill_between(pos_um, wg_bot, wg_top,
                         where=wg_present,
                         color="tomato", alpha=0.85, label="Waveguide taper")

    ax_side.set_xlabel("Position along taper (µm)")
    ax_side.set_ylabel("Transverse size (µm)")
    ax_side.set_title("Adiabatic fiber-taper to waveguide coupling — side view")
    ax_side.axhline(0, color="gray", linewidth=0.4, linestyle=":")
    ax_side.legend(loc="upper right")

    # ── bottom: dimension profiles ────────────────────────────────────────────
    ax_prof.plot(pos_um, r_nm, "o-", color="steelblue", markersize=3, label="Fiber radius (nm)")
    ax_prof.set_ylabel("Fiber radius (nm)", color="steelblue")
    ax_prof.tick_params(axis="y", labelcolor="steelblue")
    ax2 = ax_prof.twinx()
    ax2.plot(pos_um, wg_w_nm, "s--", color="tomato", markersize=3, label="WG width (nm)")
    ax2.set_ylabel("Waveguide width (nm)", color="tomato")
    ax2.tick_params(axis="y", labelcolor="tomato")
    ax_prof.set_xlabel("Position along taper (µm)")
    lines = [mpatches.Patch(color="steelblue", label="Fiber radius"),
             mpatches.Patch(color="tomato",    label="WG width")]
    ax_prof.legend(handles=lines, loc="upper right")

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate Lumerical coupling geometries by pairing fiber-taper radii with "
            "inverse-waveguide-taper widths. Waveguide is positioned so its bottom face "
            "just touches the top of the fiber."
        )
    )

    fiber = parser.add_argument_group("Fiber taper (taper_calc.py parameters, units: µm)")
    fiber.add_argument("--fiber-D1", type=float, required=True,
                       help="Fiber major diameter (µm)")
    fiber.add_argument("--fiber-D2", type=float, default=None,
                       help="Fiber minor diameter / tip (µm) — provide this OR --fiber-length")
    fiber.add_argument("--fiber-length", type=float, default=None,
                       help="Fiber taper length (mm) — computes D2 from D1, length, and angle")
    fiber.add_argument("--fiber-angle", type=float, required=True,
                       help="Fiber taper half-angle (degrees)")

    wg = parser.add_argument_group("Waveguide taper (waveguide_taper.py parameters, units: nm)")
    wg.add_argument("--wg-W1", type=float, default=500.0,
                    help="Waveguide starting width (nm), default 500")
    wg.add_argument("--wg-W2", type=float, required=True,
                    help="Waveguide tip width (nm)")
    wg.add_argument("--wg-angle", type=float, default=None,
                    help="Waveguide taper half-angle (degrees) — provide this OR --wg-length")
    wg.add_argument("--wg-length", type=float, default=None,
                    help="Waveguide taper length (nm) — provide this OR --wg-angle")

    parser.add_argument("--overlap", type=float, default=None, metavar="MM",
                        help="Overlap length (mm): distance between waveguide tip and fiber tip. "
                             "Omit to span the full fiber taper length.")
    parser.add_argument("--samples", type=int, default=5,
                        help="Number of evenly-spaced test configurations (default: 5)")
    parser.add_argument("--csv", action="store_true",
                        help="Output as CSV instead of a formatted table")
    parser.add_argument("--lsf", type=str, default=None, metavar="FILE",
                        help="Write a Lumerical script (.lsf) with arrays pre-assigned to FILE")
    parser.add_argument("--plot", action="store_true",
                        help="Show a cross-section and profile plot of the taper geometry")

    args = parser.parse_args()

    if (args.fiber_D2 is None) == (args.fiber_length is None):
        parser.error("Provide exactly one of --fiber-D2 or --fiber-length.")

    if args.fiber_D2 is not None:
        fiber_D2 = args.fiber_D2
    else:
        L_um = args.fiber_length * 1000  # mm -> µm
        theta = math.radians(args.fiber_angle)
        fiber_D2 = args.fiber_D1 - 2 * L_um * math.tan(theta)
        if fiber_D2 <= 0:
            parser.error(
                f"Computed D2 = {fiber_D2:.6f} µm ≤ 0. "
                "Reduce --fiber-length or --fiber-angle."
            )
        print(f"Computed fiber D2 : {fiber_D2*1000:.4f} nm  (R_min = {fiber_D2*500:.4f} nm)")

    configs = generate_geometries(
        fiber_angle_deg=args.fiber_angle,
        fiber_D1_um=args.fiber_D1,
        fiber_D2_um=fiber_D2,
        wg_W1_nm=args.wg_W1,
        wg_W2_nm=args.wg_W2,
        wg_angle_deg=args.wg_angle,
        wg_length_nm=args.wg_length,
        n_points=args.samples,
        overlap_mm=args.overlap,
    )

    fields = ["point", "fiber_radius_nm", "wg_width_nm", "wg_height_nm", "wg_z_center_nm"]

    if args.plot:
        visualize_geometry(configs)

    if args.lsf:
        def fmt_vec(values):
            return "[" + "; ".join(f"{v:.6e}" for v in values) + "]"

        fiber_radii   = [c["fiber_radius_nm"]  for c in configs]
        wg_widths     = [c["wg_width_nm"]       for c in configs]
        wg_heights    = [c["wg_height_nm"]      for c in configs]
        wg_z_centers  = [c["wg_z_center_nm"]    for c in configs]
        positions_um  = [c["position_um"]        for c in configs]

        to_m     = lambda vals: [v / 1e9 for v in vals]   # nm → m
        um_to_m  = lambda vals: [v / 1e6 for v in vals]   # µm → m

        with open(args.lsf, "w") as f:
            f.write("# Auto-generated by lumerical_geometry.py — do not edit by hand\n")
            f.write("# Units: m\n\n")
            f.write(f"positions     = {fmt_vec(um_to_m(positions_um))};\n")
            f.write(f"fiber_radii   = {fmt_vec(to_m(fiber_radii))};\n")
            f.write(f"wg_widths     = {fmt_vec(to_m(wg_widths))};\n")
            f.write(f"wg_heights    = {fmt_vec(to_m(wg_heights))};\n")
            f.write(f"wg_z_centers  = {fmt_vec(to_m(wg_z_centers))};\n")
        print(f"Wrote {len(configs)} configurations to {args.lsf}")

    elif args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=fields)
        writer.writeheader()
        for i, c in enumerate(configs):
            writer.writerow({"point": i, **c})
    else:
        print(f"{'Point':>5}  {'Fiber R (nm)':>13}  {'WG Width (nm)':>14}  "
              f"{'WG Height (nm)':>15}  {'WG z-center (nm)':>17}")
        print("-" * 72)
        for i, c in enumerate(configs):
            print(
                f"{i:>5}  "
                f"{c['fiber_radius_nm']:>13.3f}  "
                f"{c['wg_width_nm']:>14.3f}  "
                f"{c['wg_height_nm']:>15.1f}  "
                f"{c['wg_z_center_nm']:>17.3f}"
            )


if __name__ == "__main__":
    main()
