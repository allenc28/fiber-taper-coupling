import argparse
import math


HEIGHT_NM = 220.0  # fixed slab height (nm)
WIDTH_START_NM = 500.0  # starting width (nm)


def calculate_taper(W1_nm: float, W2_nm: float, angle_deg: float = None, length_nm: float = None):
    """
    Linear inverse taper narrowing along the width axis only; height is fixed.

    W1_nm     : starting width (nm), default 500
    W2_nm     : tip width (nm)
    angle_deg : full opening angle of the taper (degrees) — provide this OR length_nm
    length_nm : taper length (nm) — provide this OR angle_deg

    Returns (taper_length_nm, half_angle_deg).
    """
    if W1_nm <= W2_nm:
        raise ValueError("W1 must be greater than W2 (taper narrows toward tip).")
    if W2_nm <= 0:
        raise ValueError("Tip width W2 must be positive.")
    if (angle_deg is None) == (length_nm is None):
        raise ValueError("Provide exactly one of --angle or --length.")

    delta_W = W1_nm - W2_nm

    if angle_deg is not None:
        if angle_deg <= 0 or angle_deg >= 90:
            raise ValueError("Half-angle must be between 0 and 90 degrees (exclusive).")
        theta = math.radians(angle_deg)
        taper_length = delta_W / (2 * math.tan(theta))
        half_angle_deg = angle_deg
    else:
        if length_nm <= 0:
            raise ValueError("Taper length must be positive.")
        taper_length = length_nm
        theta = math.atan(delta_W / (2 * taper_length))
        half_angle_deg = math.degrees(theta)

    return taper_length, half_angle_deg


def sample_widths(W1_nm: float, W2_nm: float, taper_length_nm: float, n_points: int):
    """
    Return (positions_nm, widths_nm) sampled evenly from z=0 (W1) to z=taper_length (W2).
    Height is fixed at HEIGHT_NM throughout.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    positions = [taper_length_nm * i / (n_points - 1) for i in range(n_points)]
    widths = [W1_nm + (W2_nm - W1_nm) * z / taper_length_nm for z in positions]
    return positions, widths


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Inverse waveguide taper calculator (220 nm x 500 nm -> narrow tip). "
            "Provide either --angle (half-angle) or --length to define the taper geometry."
        )
    )
    parser.add_argument("--W1", type=float, default=WIDTH_START_NM,
                        help=f"Starting width (nm), default {WIDTH_START_NM}")
    parser.add_argument("--W2", type=float, required=True,
                        help="Tip width (nm)")
    parser.add_argument("--angle", type=float, default=None,
                        help="Taper half-angle (degrees)")
    parser.add_argument("--length", type=float, default=None,
                        help="Taper length (nm)")
    parser.add_argument("--samples", type=int, default=None,
                        help="Number of evenly-spaced sample points along the taper (for Lumerical)")
    args = parser.parse_args()

    taper_length, half_angle = calculate_taper(args.W1, args.W2, args.angle, args.length)

    print(f"Height (fixed) : {HEIGHT_NM:.1f} nm")
    print(f"Width start    : {args.W1:.1f} nm")
    print(f"Width tip      : {args.W2:.1f} nm")
    print(f"Taper length   : {taper_length:.3f} nm  ({taper_length / 1000:.4f} µm)")
    print(f"Half-angle     : {half_angle:.4f} deg")

    if args.samples is not None:
        positions, widths = sample_widths(args.W1, args.W2, taper_length, args.samples)
        print(f"\n{'Point':>5}  {'Position (nm)':>14}  {'Width (nm)':>11}  {'Height (nm)':>12}")
        print("-" * 49)
        for i, (z, w) in enumerate(zip(positions, widths)):
            print(f"{i:>5}  {z:>14.3f}  {w:>11.3f}  {HEIGHT_NM:>12.1f}")


if __name__ == "__main__":
    main()
