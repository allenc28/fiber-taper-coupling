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
import sys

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
):
    """
    Returns a list of dicts, one per test point:
      fiber_radius_nm, wg_width_nm, wg_height_nm, wg_z_center_nm
    """
    # Fiber: sample_diameters returns µm -> convert to nm radii
    _, fiber_diameters_um = sample_diameters(fiber_angle_deg, fiber_D1_um, fiber_D2_um, n_points)
    fiber_radii_nm = [d * 1000 / 2 for d in fiber_diameters_um]

    # Waveguide: resolve taper length then sample widths
    wg_length, _ = wg_calculate_taper(wg_W1_nm, wg_W2_nm, wg_angle_deg, wg_length_nm)
    _, wg_widths_nm = sample_widths(wg_W1_nm, wg_W2_nm, wg_length, n_points)

    configs = []
    for r, w in zip(fiber_radii_nm, wg_widths_nm):
        z_center = r + HEIGHT_NM / 2   # bottom of waveguide touches fiber surface
        configs.append({
            "fiber_radius_nm": r,
            "wg_width_nm": w,
            "wg_height_nm": HEIGHT_NM,
            "wg_z_center_nm": z_center,
        })
    return configs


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
    fiber.add_argument("--fiber-D2", type=float, required=True,
                       help="Fiber minor diameter / tip (µm)")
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

    parser.add_argument("--samples", type=int, default=5,
                        help="Number of evenly-spaced test configurations (default: 5)")
    parser.add_argument("--csv", action="store_true",
                        help="Output as CSV instead of a formatted table")

    args = parser.parse_args()

    configs = generate_geometries(
        fiber_angle_deg=args.fiber_angle,
        fiber_D1_um=args.fiber_D1,
        fiber_D2_um=args.fiber_D2,
        wg_W1_nm=args.wg_W1,
        wg_W2_nm=args.wg_W2,
        wg_angle_deg=args.wg_angle,
        wg_length_nm=args.wg_length,
        n_points=args.samples,
    )

    fields = ["point", "fiber_radius_nm", "wg_width_nm", "wg_height_nm", "wg_z_center_nm"]

    if args.csv:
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
