from Perception.filters.extended_kalman_filter import ExtendedKalmanFilter
import numpy as np
from Localization.measurement_models.gnss_specific._geodesy import (
    ecef_to_enu,
    geodetic_to_ecef,
    geodetic_to_ecef_jacobian,
)
def predict_gnss(state, antenna_offset_body_xy):
    """Return the predicted antenna position in ENU and its state Jacobian."""
    east, north, yaw, _gyro_bias = state
    dx, dy = antenna_offset_body_xy

    c, s = np.cos(yaw), np.sin(yaw)
    offset_east = c * dx - s * dy
    offset_north = s * dx + c * dy

    prediction = np.array([east + offset_east, north + offset_north])
    H = np.array([
        [1.0, 0.0, -offset_north, 0.0],
        [0.0, 1.0,  offset_east,  0.0],
    ])
    return prediction, H



def prepare_gnss_fix(phi_rad, lambda_rad, height_m, R_geo,
                     origin_ecef_m, ecef_to_enu_rotation):
    """Return the measured antenna position and covariance in East–North."""
    point_ecef = geodetic_to_ecef(phi_rad, lambda_rad, height_m)
    point_enu = ecef_to_enu(point_ecef, origin_ecef_m, ecef_to_enu_rotation)

    J_ecef = geodetic_to_ecef_jacobian(phi_rad, lambda_rad, height_m)
    J_en = (ecef_to_enu_rotation @ J_ecef)[:2, :]
    R_en = J_en @ R_geo @ J_en.T

    return point_enu[:2], R_en

def make_gnss_ekf(x0, P0, Q, R, *, f, jacobian_f, antenna_offset_body_xy):
    """Build the existing EKF for the planar ENU state [east, north, yaw, gyro_bias]."""
    antenna_offset = np.array(antenna_offset_body_xy, dtype=float, copy=True)

    def h(state):
        position, _ = predict_gnss(state, antenna_offset)
        return position

    def jacobian_h(state):
        _, H = predict_gnss(state, antenna_offset)
        return H

    return ExtendedKalmanFilter(
        x0=x0,
        P0=P0,
        Q=Q,
        R=R,
        f=f,
        jacobian_f=jacobian_f,
        h=h,
        jacobian_h=jacobian_h,
        measurement_dim=2,
        state_angle_indices=(2,),
        measurement_angle_indices=(),
    )

def antenna_velocity_from_fixes(previous_en_m, current_en_m,
                                previous_time_s, current_time_s):
    """Estimate average antenna velocity over two successive GNSS fixes."""
    dt = current_time_s - previous_time_s
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("GNSS timestamps must be finite and strictly increasing")

    previous = np.asarray(previous_en_m, dtype=float)
    current = np.asarray(current_en_m, dtype=float)
    if (previous.shape != (2,) or current.shape != (2,)
            or not np.isfinite([previous, current]).all()):
        raise ValueError("Expected finite East–North fixes of shape (2,)")

    return (current - previous) / dt