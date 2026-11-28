"""Timestamped measurement dispatch for an initialized planar ego EKF."""

from math import isfinite

from Perception.tracking.types import Measurement, MeasurementSpaceIdentity

from .types import PlanarEgoState


IMU = MeasurementSpaceIdentity("planar_imu", ("accel_x_mps2", "gyro_z_radps"), 2)
WHEEL = MeasurementSpaceIdentity("forward_wheel_speed", ("speed_mps",), 1)
GNSS = MeasurementSpaceIdentity("gnss_antenna_en", ("east_m", "north_m"), 2)


class PlanarEgoEstimator:
    """Coordinate time and sensor updates for the existing six-state model."""

    def __init__(self, ekf, timestamp_s, *, parent_frame, body_frame,
                 set_motion, update_wheel, yaw_rate, gnss_updates=None):
        if not isfinite(timestamp_s):
            raise ValueError("Initial epoch must be finite")
        self.ekf = ekf
        self.timestamp_s = timestamp_s
        self.parent_frame = parent_frame
        self.body_frame = body_frame
        self._set_motion = set_motion
        self._update_wheel = update_wheel
        self._yaw_rate = yaw_rate
        self.gnss_updates = gnss_updates
        self.last_gnss_decision = None
        self._last_gnss_epoch = timestamp_s

    def advance_to(self, timestamp_s):
        if not isfinite(timestamp_s) or timestamp_s < self.timestamp_s:
            raise ValueError("Measurement epoch is invalid or precedes the estimator")
        if timestamp_s > self.timestamp_s:
            self.ekf.predict(timestamp_s - self.timestamp_s)
            self.timestamp_s = timestamp_s

    def process(self, measurement: Measurement) -> None:
        identity = measurement.measurement_space_identity
        epoch = measurement.timestamp_s
        if epoch is None:
            raise ValueError("Measurement epoch is required")
        if identity not in (IMU, WHEEL, GNSS):
            raise ValueError("Unsupported localization measurement identity")
        expected = self.parent_frame if identity == GNSS else self.body_frame
        if measurement.coordinate_frame != expected:
            raise ValueError(f"Expected measurement frame {expected!r}")
        if identity == GNSS:
            if epoch <= self._last_gnss_epoch:
                raise ValueError("Duplicate or out-of-order GNSS fix")
            if measurement.covariance is None:
                raise ValueError("GNSS observation requires EN covariance")

        self.advance_to(epoch)
        z = measurement.value
        if identity == IMU:
            self._set_motion(*z)
        elif identity == WHEEL:
            self._update_wheel(z[0], measurement.covariance)
        elif self.gnss_updates is None:
            self.ekf.update(z, R=measurement.covariance)
            self._last_gnss_epoch = epoch
        else:
            self.last_gnss_decision = self.gnss_updates.update(
                self.ekf, epoch, z, measurement.covariance,
            )
            self._last_gnss_epoch = epoch

    def estimate(self):
        return PlanarEgoState(self.ekf.x, self.ekf.P).to_estimate(
            self.timestamp_s, parent_frame=self.parent_frame, body_frame=self.body_frame,
            body_yaw_rate_radps=self._yaw_rate(),
        )
