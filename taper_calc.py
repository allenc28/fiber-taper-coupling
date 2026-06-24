import argparse
import math


def calculate_taper(angle_deg: float, D1: float, D2: float, etch_rate: float):
    """
    angle_deg : half-angle of the taper (degrees)
    D1        : major diameter (µm)
    D2        : minor diameter (µm)
    etch_rate : radial etch rate (µm/min)
    """
    if D1 <= D2:
        raise ValueError("D1 (major diameter) must be greater than D2 (minor diameter).")
    if angle_deg <= 0 or angle_deg >= 90:
        raise ValueError("Half-angle must be between 0 and 90 degrees (exclusive).")
    if etch_rate <= 0:
        raise ValueError("Etch rate must be positive.")

    theta = math.radians(angle_deg)
    delta_D = D1 - D2

    taper_length = delta_D / (2 * math.tan(theta))   # µm
    duration = delta_D / (2 * etch_rate)              # min

    return taper_length, duration


def sample_diameters(angle_deg: float, D1: float, D2: float, n_points: int):
    """
    Return (positions, diameters) — two lists of length n_points.

    Positions are evenly spaced from 0 (D1 end) to the full taper length (D2 end).
    Diameter at position z: D(z) = D1 - 2*z*tan(theta)
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    theta = math.radians(angle_deg)
    taper_length = (D1 - D2) / (2 * math.tan(theta))

    positions = [taper_length * i / (n_points - 1) for i in range(n_points)]
    diameters = [D1 - 2 * z * math.tan(theta) for z in positions]
    return positions, diameters


def main():
    parser = argparse.ArgumentParser(
        description="Calculate fiber taper length and etch duration."
    )
    parser.add_argument("--angle", type=float, required=True,
                        help="Taper half-angle (degrees)")
    parser.add_argument("--D1", type=float, required=True,
                        help="Major diameter (µm)")
    parser.add_argument("--D2", type=float, required=True,
                        help="Minor diameter (µm)")
    parser.add_argument("--etch-rate", type=float, required=True,
                        help="Radial etch rate (µm/min)")
    parser.add_argument("--samples", type=int, default=None,
                        help="Number of evenly-spaced diameter samples along the taper (for Lumerical test points)")
    args = parser.parse_args()

    length, duration = calculate_taper(args.angle, args.D1, args.D2, args.etch_rate)

    print(f"Taper length : {length:.3f} µm  ({length / 1000:.4f} mm)")
    print(f"Etch duration: {duration:.3f} min ({duration * 60:.1f} s)")

    if args.samples is not None:
        positions, diameters = sample_diameters(args.angle, args.D1, args.D2, args.samples)
        print(f"\n{'Point':>5}  {'Position (µm)':>14}  {'Diameter (µm)':>14}")
        print("-" * 38)
        for i, (z, d) in enumerate(zip(positions, diameters)):
            print(f"{i:>5}  {z:>14.3f}  {d:>14.3f}")

if __name__ == "__main__":
    main()
