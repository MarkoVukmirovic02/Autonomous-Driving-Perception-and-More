# Creating transfomations from longitude latitude altitude into the Earth Fixed Earth Centered coordinates (EFEC)


import numpy as np


WGS84_A_M = 6_378_137.0
WGS84_INV_F = 298.257223563
WGS84_F = 1.0 / WGS84_INV_F
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

def geodetic_to_ecef(phi_rad, lambda_rad, h_m):
    """Convert WGS 84 latitude, longitude, and ellipsoidal height to ECEF metres."""
    a = WGS84_A_M
    e2 = WGS84_E2

    sin_phi = np.sin(phi_rad)
    cos_phi = np.cos(phi_rad)
    N = a / np.sqrt(1.0 - e2 * sin_phi**2)

    X_ecef = (N + h_m) * cos_phi * np.cos(lambda_rad)
    Y_ecef = (N + h_m) * cos_phi * np.sin(lambda_rad)
    Z_ecef = (N * (1.0 - e2) + h_m) * sin_phi

    return X_ecef, Y_ecef, Z_ecef


def ecef_to_geodetic(x_m, y_m, z_m):
    """Convert one near-surface WGS 84 ECEF point to (lat rad, lon rad, height m)."""
    a = WGS84_A_M
    e2 = WGS84_E2

    if not np.all(np.isfinite([x_m, y_m, z_m])):
        raise ValueError("ECEF coordinates must be finite.")

    r = np.hypot(x_m, y_m)

    if r == 0.0:
        if z_m == 0.0:
            raise ValueError("Geodetic coordinates are undefined at Earth's centre.")
        b = a * np.sqrt(1.0 - e2)
        phi_rad = np.copysign(np.pi / 2.0, z_m)
        return phi_rad, 0.0, abs(z_m) - b  # Choose zero longitude on the polar axis.

    lambda_rad = np.arctan2(y_m, x_m)
    phi_rad = np.arctan2(z_m, r * (1.0 - e2))

    for _ in range(15):
        sin_phi = np.sin(phi_rad)
        N = a / np.sqrt(1.0 - e2 * sin_phi**2)
        next_phi = np.arctan2(z_m + e2 * N * sin_phi, r)

        if abs(next_phi - phi_rad) <= 1e-12:
            phi_rad = next_phi
            break

        phi_rad = next_phi
    else:
        raise ValueError("ECEF-to-geodetic latitude iteration did not converge.")

    sin_phi = np.sin(phi_rad)
    h_m = (
        r * np.cos(phi_rad)
        + z_m * sin_phi
        - a * np.sqrt(1.0 - e2 * sin_phi**2)
    )
    return phi_rad, lambda_rad, h_m


def ecef_to_enu_rotation(phi0_rad, lambda0_rad):
    """Return the rotation from ECEF axes to ENU axes at the fixed origin."""
    sin_phi, cos_phi = np.sin(phi0_rad), np.cos(phi0_rad)
    sin_lon, cos_lon = np.sin(lambda0_rad), np.cos(lambda0_rad)

    return np.array([
        [-sin_lon,            cos_lon,           0.0],
        [-sin_phi * cos_lon, -sin_phi * sin_lon, cos_phi],
        [ cos_phi * cos_lon,  cos_phi * sin_lon, sin_phi],
    ])


def ecef_to_enu(point_ecef_m, origin_ecef_m, rotation):
    """Express one ECEF point as ENU metres relative to a fixed origin."""
    displacement = np.asarray(point_ecef_m) - np.asarray(origin_ecef_m)
    return rotation @ displacement


def enu_to_ecef(point_enu_m, origin_ecef_m, rotation):
    """Express one local ENU point as an absolute ECEF point in metres."""
    return np.asarray(origin_ecef_m) + rotation.T @ np.asarray(point_enu_m)



def geodetic_to_ecef_jacobian(phi_rad, lambda_rad, h_m):
    """Return d(X, Y, Z)/d(latitude_rad, longitude_rad, height_m)."""
    sin_phi, cos_phi = np.sin(phi_rad), np.cos(phi_rad)
    sin_lon, cos_lon = np.sin(lambda_rad), np.cos(lambda_rad)

    w = np.sqrt(1.0 - WGS84_E2 * sin_phi**2)
    prime_vertical_radius = WGS84_A_M / w
    meridian_radius = WGS84_A_M * (1.0 - WGS84_E2) / w**3

    north = np.array([-sin_phi * cos_lon, -sin_phi * sin_lon, cos_phi])
    east = np.array([-sin_lon, cos_lon, 0.0])
    up = np.array([cos_phi * cos_lon, cos_phi * sin_lon, sin_phi])

    return np.column_stack((
        (meridian_radius + h_m) * north,
        (prime_vertical_radius + h_m) * cos_phi * east,
        up,
    ))
