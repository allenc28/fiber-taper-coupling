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

    overlap_mm controls the distance between the waveguide tip (W2) and the
    fiber tip: the waveguide starts transitioning overlap_mm before the fiber
    tip and reaches W1 exactly at the fiber tip.  Positions earlier than that
    keep the waveguide clamped at W2.  None (default) = full overlap, i.e.
    waveguide spans the entire fiber taper length.
    """
    # Fiber: sample_diameters returns positions (µm) and diameters (µm)
    fiber_positions_um, fiber_diameters_um = sample_diameters(fiber_angle_deg, fiber_D1_um, fiber_D2_um, n_points)
    fiber_radii_nm = [d * 1000 / 2 for d in fiber_diameters_um]

    fiber_length_mm = fiber_positions_um[-1] / 1000  # full taper length

    if overlap_mm is None:
        # Default: waveguide transitions over the full fiber taper length.
        wg_length, _ = wg_calculate_taper(wg_W1_nm, wg_W2_nm, wg_angle_deg, wg_length_nm)
        _, wg_widths_nm = sample_widths(wg_W1_nm, wg_W2_nm, wg_length, n_points)
        wg_widths_nm = list(reversed(wg_widths_nm))
    else:
        # Waveguide tip (W2) appears overlap_mm before the fiber tip;
        # waveguide wide end (W1) coincides with the fiber tip.
        wg_start_mm = fiber_length_mm - overlap_mm
        wg_widths_nm = []
        for pos_um in fiber_positions_um:
            pos_mm = pos_um / 1000
            if pos_mm <= wg_start_mm:
                wg_widths_nm.append(0.0)   # waveguide not present yet
            else:
                frac = (pos_mm - wg_start_mm) / overlap_mm
                wg_widths_nm.append(wg_W2_nm + frac * (wg_W1_nm - wg_W2_nm))

    configs = []
    for pos_um, r, w in zip(fiber_positions_um, fiber_radii_nm, wg_widths_nm):
        z_center = r + HEIGHT_NM / 2   # bottom of waveguide touches fiber surface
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
    Two-panel figure:
      Top   : fiber radius and waveguide width vs. sample index along the taper.
      Bottom : cross-section views at 5 evenly-spaced sample points showing the
               fiber circle and waveguide rectangle to scale.
    All dimensions in nm.
    """
    positions_mm = [c["position_um"] / 1000 for c in configs]
    fiber_radii  = [c["fiber_radius_nm"]    for c in configs]
    wg_widths    = [c["wg_width_nm"]        for c in configs]
    wg_heights   = [c["wg_height_nm"]       for c in configs]
    wg_z_centers = [c["wg_z_center_nm"]     for c in configs]

    fig = plt.figure(figsize=(14, 8))
    gs  = fig.add_gridspec(2, 5, hspace=0.45, wspace=0.4)

    # ── top panel: dimension profiles ────────────────────────────────────────
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.plot(positions_mm, fiber_radii, "o-", color="steelblue", label="Fiber radius (nm)")
    ax_top.set_ylabel("Fiber radius (nm)", color="steelblue")
    ax_top.tick_params(axis="y", labelcolor="steelblue")
    ax2 = ax_top.twinx()
    ax2.plot(positions_mm, wg_widths, "s--", color="tomato", label="WG width (nm)")
    ax2.set_ylabel("Waveguide width (nm)", color="tomato")
    ax2.tick_params(axis="y", labelcolor="tomato")
    ax_top.set_xlabel("Taper length (mm)")
    ax_top.set_title("Fiber radius and waveguide width along the adiabatic taper")
    lines = [mpatches.Patch(color="steelblue", label="Fiber radius"),
             mpatches.Patch(color="tomato",    label="WG width")]
    ax_top.legend(handles=lines, loc="upper right")

    # ── bottom row: cross-section at 5 evenly-spaced points ──────────────────
    n = len(configs)
    snapshot_indices = [int(round(i * (n - 1) / 4)) for i in range(5)]

    for col, idx in enumerate(snapshot_indices):
        ax = fig.add_subplot(gs[1, col], aspect="equal")
        r  = fiber_radii[idx]
        w  = wg_widths[idx]
        h  = wg_heights[idx]
        zc = wg_z_centers[idx]

        pad = r * 0.3
        lim = r + h + pad
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)

        fiber_circle = plt.Circle((0, 0), r, color="steelblue", alpha=0.4, label="Fiber")
        ax.add_patch(fiber_circle)

        wg_rect = mpatches.FancyBboxPatch(
            (-w / 2, zc - h / 2), w, h,
            boxstyle="square,pad=0", color="tomato", alpha=0.6, label="Waveguide"
        )
        ax.add_patch(wg_rect)

        ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
        ax.set_title(f"pt {idx}\nR={r:.0f} nm\nW={w:.0f} nm", fontsize=7)
        ax.set_xlabel("y (nm)", fontsize=7)
        ax.set_ylabel("z (nm)", fontsize=7)
        ax.tick_params(labelsize=6)

    fig.suptitle("Taper coupling geometry", fontsize=13, fontweight="bold")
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

        to_m = lambda vals: [v / 1e9 for v in vals]

        with open(args.lsf, "w") as f:
            f.write("# Auto-generated by lumerical_geometry.py — do not edit by hand\n")
            f.write("# Units: m\n\n")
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
