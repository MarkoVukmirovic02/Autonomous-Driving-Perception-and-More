"""Position-only GNSS fallback for loss of both IMU and wheel speed."""

from math import isfinite

import numpy as np

from Perception.filters.kalman_filter import KalmanFilter
from Perception.measurement_models.linear.linear_base import LinearMeasurementModel
from Perception.motion_models.linear.cv import ConstantVelocityModel

from Localization.measurement_models.gnss_specific.gnss_updates import GnssUpdates


class _AntennaPosition(LinearMeasurementModel):
    name = "GNSS antenna position"
    state_dim = 4
    measurement_dim = 2
    angle_indices = ()

    def __init__(self, covariance):
        self.covariance = np.array(covariance, dtype=float, copy=True)

    def measurement_matrix(self):
        return np.eye(2, 4)

    def measurement_noise(self):
        return self.covariance.copy()


class _PositionKalmanFilter(KalmanFilter):
    """Expose the prediction method expected by the shared GNSS policy."""

    def predict_measurement(self, R=None):
        return self.measurement_prediction(R=R)


class GnssVelocityFallback:
    """Estimate antenna [East, North, v_East, v_North] in the configured ENU frame.

    The ego estimator owns sensor-health decisions and creates this fallback
    when both motion inputs are unavailable. Use the last fused belief at
    handoff, then deliver only newer fixes. No body yaw is estimated here.
    """

    def __init__(self, ego, timestamp_s, *, parent_frame, antenna_offset_body_xy,
                 last_gyro_z_radps, gyro_variance_radps2, initial_fix_covariance,
                 acceleration_intensity, timeout_s, last_gnss_fix_s=None):
        if not isfinite(timestamp_s) or (last_gnss_fix_s is not None and
                                        last_gnss_fix_s > timestamp_s):
            raise ValueError("Invalid handoff or GNSS timestamp")
        if not isinstance(parent_frame, str) or not parent_frame.strip():
            raise ValueError("parent_frame is required")
        if (not isfinite(last_gyro_z_radps) or not isfinite(gyro_variance_radps2)
                or gyro_variance_radps2 < 0):
            raise ValueError("Last gyro rate and its variance must be valid")
        offset = np.asarray(antenna_offset_body_xy, dtype=float)
        if offset.shape != (2,) or not np.all(np.isfinite(offset)):
            raise ValueError("Expected a finite body-frame XY antenna offset")

        east, north, yaw, speed, gyro_bias, _ = ego.x
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        skew = np.array([[0., -1.], [1., 0.]])
        forward = rotation[:, 0]
        lever = rotation @ offset
        tangent = skew @ lever
        rate = last_gyro_z_radps - gyro_bias
        velocity = speed * forward + rate * tangent
        x0 = np.r_[[east, north] + lever, velocity]

        J = np.zeros((4, 6))
        J[:2, :2] = np.eye(2)
        J[:2, 2] = tangent
        J[2:, 2] = skew @ velocity
        J[2:, 3] = forward
        J[2:, 4] = -tangent
        P0 = J @ ego.P @ J.T
        P0[2:, 2:] += gyro_variance_radps2 * np.outer(tangent, tangent)

        self.parent_frame = parent_frame
        self.timestamp_s = timestamp_s
        self.handoff_s = timestamp_s
        self.policy = GnssUpdates(timeout_s=timeout_s, initial_fix_s=last_gnss_fix_s)
        self.filter = _PositionKalmanFilter(
            x0, P0, ConstantVelocityModel(
                2, noise_model="white_acceleration", noise_intensity=acceleration_intensity,
            ), _AntennaPosition(initial_fix_covariance),
        )

    def advance_to(self, timestamp_s):
        if not isfinite(timestamp_s) or timestamp_s < self.timestamp_s:
            raise ValueError("Fallback time must be finite and nondecreasing")
        if timestamp_s > self.timestamp_s:
            self.filter.predict(timestamp_s - self.timestamp_s)
            self.timestamp_s = timestamp_s

    def process_fix(self, timestamp_s, position_en_m, covariance_en_m2, *, parent_frame):
        if parent_frame != self.parent_frame:
            raise ValueError("GNSS fix and fallback use different parent frames")
        if timestamp_s <= self.handoff_s:
            raise ValueError("GNSS fix must be newer than the handoff belief")
        self.advance_to(timestamp_s)
        return self.policy.update(self.filter, timestamp_s, position_en_m, covariance_en_m2)

    def status(self):
        return self.policy.status_at(self.timestamp_s)

    def snapshot(self):
        """Return detached antenna position/velocity state and full covariance."""
        return self.filter.state_snapshot()
