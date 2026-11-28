"""Radar motion evidence used only for new birth eligibility."""
import numpy as np


def birth_motion_evidence(
    measurements,
    geometry,
    *,
    minimum_radial_speed=0.5,
    sigma_multiplier=2.0,
):
    """Test ego-compensated radial motion.

    Assumes:
    - measurements are [range, left bearing, receding-positive range rate];
    - ideal known planar sensor geometry;
    - covariance describes the supplied cluster measurement.

    Returns:
        allowed: boolean mask
        radial_speed: estimated absolute object radial velocity
        radial_std: first-order measurement standard deviation

    Positive evidence establishes radial motion under these assumptions.
    Lack of evidence does not establish stationarity.
    """
    for name, value in (
        ("minimum_radial_speed", minimum_radial_speed),
        ("sigma_multiplier", sigma_multiplier),
    ):
        if (
            isinstance(value, bool)
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and nonnegative")

    measurements = tuple(measurements)
    radial_speed = np.empty(len(measurements))
    radial_std = np.empty(len(measurements))

    for j, measurement in enumerate(measurements):
        z = np.asarray(measurement.value, dtype=float)

        if z.shape != (3,) or not np.all(np.isfinite(z)):
            raise ValueError("Expected finite [range, bearing, range rate]")
        if measurement.covariance is None:
            raise ValueError("Explicit radar covariance is required")
        if measurement.timestamp_s != geometry.timestamp_s:
            raise ValueError("Measurement and geometry timestamps differ")

        R = np.asarray(measurement.covariance, dtype=float)
        if (
            R.shape != (3, 3)
            or not np.all(np.isfinite(R))
            or not np.allclose(R, R.T, rtol=0, atol=1e-10)
        ):
            raise ValueError("Expected a finite symmetric 3x3 covariance")
        if np.linalg.eigvalsh(R).min() < -1e-10:
            raise ValueError("Covariance must be positive semidefinite")

        bearing = z[1]

        unit_sensor = np.array([
            np.cos(bearing), np.sin(bearing)
        ])
        tangent_sensor = np.array([
            -np.sin(bearing), np.cos(bearing)
        ])

        unit_world = geometry.rotation @ unit_sensor
        tangent_world = geometry.rotation @ tangent_sensor

        # measured range rate = u . (object velocity - sensor velocity)
        radial_speed[j] = z[2] + unit_world @ geometry.velocity

        # Bearing uncertainty also affects ego-motion compensation.
        gradient = np.array([
            0.0,
            tangent_world @ geometry.velocity,
            1.0,
        ])
        variance = float(gradient @ R @ gradient)
        radial_std[j] = np.sqrt(max(variance, 0.0))

    threshold = np.maximum(
        minimum_radial_speed,
        sigma_multiplier * radial_std,
    )
    allowed = np.abs(radial_speed) >= threshold

    return allowed, radial_speed, radial_std