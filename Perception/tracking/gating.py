"""Measurement gating for already-predicted tracks.

Neither method predicts tracks nor changes their state beliefs.

validate:
    General path using each track's innovation diagnostics.
    Supports the existing filter/IMM interface.

validate_shared_covariance:
    Optimized path for linear Kalman filters exposing measurement_model.
    Requires identical measurement covariances across detections.
    Computes measurement prediction and Cholesky factor once per track.
"""

from numbers import Integral

import numpy as np
from scipy.stats import chi2


def gate_threshold_from_probability(gate_probability, measurement_dim):
    gate_probability = float(gate_probability)

    if (
        not np.isfinite(gate_probability)
        or not 0 < gate_probability < 1
    ):
        raise ValueError(
            "gate_probability must be finite and between 0 and 1"
        )

    if (
        isinstance(measurement_dim, bool)
        or not isinstance(measurement_dim, Integral)
        or measurement_dim <= 0
    ):
        raise ValueError("measurement_dim must be a positive integer")

    return float(chi2.ppf(gate_probability, df=measurement_dim))


class Gating:
    def __init__(self, gate_probability, measurement_dim):
        self.gate_threshold = gate_threshold_from_probability(
            gate_probability,
            measurement_dim,
        )
        self.gate_probability = float(gate_probability)
        self.measurement_dim = int(measurement_dim)

    def _validate_measurements(self, measurements):
        """Check measurement values without changing supplied objects."""
        for measurement in measurements:
            value = np.asarray(measurement.value, dtype=float)

            if value.shape != (self.measurement_dim,):
                raise ValueError(
                    "measurement.value must have shape "
                    f"({self.measurement_dim},)"
                )

            if not np.all(np.isfinite(value)):
                raise ValueError(
                    "measurement.value must contain finite values"
                )

    def validate(self, tracks, measurements):
        """General reference path, including existing IMM support."""
        tracks = tuple(tracks)
        measurements = tuple(measurements)

        self._validate_measurements(measurements)

        shape = (len(tracks), len(measurements))
        distances = np.zeros(shape, dtype=float)
        gate = np.zeros(shape, dtype=bool)

        for i, track in enumerate(tracks):
            for j, measurement in enumerate(measurements):
                diagnostics = track.innovation_diagnostics(
                    measurement.value,
                    R=measurement.covariance,
                )

                distance_squared = float(diagnostics.nis)

                if (
                    not np.isfinite(distance_squared)
                    or distance_squared < 0
                ):
                    raise ValueError(
                        "Squared Mahalanobis distance must be "
                        "finite and nonnegative"
                    )

                distances[i, j] = distance_squared
                gate[i, j] = (
                    distance_squared <= self.gate_threshold
                )

        return distances, gate

    def validate_shared_covariance(self, tracks, measurements):
        """Optimized gating for linear Kalman filters with shared R.

        Use this explicitly for the Cartesian CV Kalman-filter experiment.
        Do not use it for IMM or arbitrary nonlinear-filter interfaces.

        Each track must expose:
            measurement_prediction(R=...)
            measurement_model.validate_measurement(...)
            measurement_model.residual(...)

        Returned matrices have shape (tracks, measurements).
        """
        tracks = tuple(tracks)
        measurements = tuple(measurements)

        self._validate_measurements(measurements)

        shape = (len(tracks), len(measurements))
        distances = np.zeros(shape, dtype=float)
        gate = np.zeros(shape, dtype=bool)

        if not measurements:
            return distances, gate

        shared_R = np.asarray(
            measurements[0].covariance,
            dtype=float,
        )

        expected_shape = (
            self.measurement_dim,
            self.measurement_dim,
        )

        if shared_R.shape != expected_shape:
            raise ValueError(
                "measurement.covariance must have shape "
                f"{expected_shape}"
            )

        if not np.all(np.isfinite(shared_R)):
            raise ValueError(
                "measurement.covariance must contain finite values"
            )

        for measurement in measurements:
            covariance = np.asarray(
                measurement.covariance,
                dtype=float,
            )

            if not np.array_equal(covariance, shared_R):
                raise ValueError(
                    "Shared-covariance gating requires identical "
                    "measurement covariances"
                )

        for i, track in enumerate(tracks):
            # Import locally so the general path does not depend on this
            # optimized path's concrete filter type.
            from Perception.filters.kalman_filter import KalmanFilter

            if not isinstance(track, KalmanFilter):
                raise TypeError(
                    "validate_shared_covariance currently supports "
                    "KalmanFilter instances only; use validate() "
                    "for IMM, EKF, UKF or other track types"
                )

            # Existing filter code validates R and builds S.
            prediction = track.measurement_prediction(R=shared_R)
            predicted_mean = np.asarray(prediction.mean, dtype=float)
            innovation_covariance = np.asarray(
                prediction.covariance,
                dtype=float,
            )

            if predicted_mean.shape != (self.measurement_dim,):
                raise ValueError(
                    "Predicted measurement mean has incompatible shape"
                )

            if innovation_covariance.shape != expected_shape:
                raise ValueError(
                    "Innovation covariance has incompatible shape"
                )

            if (
                not np.all(np.isfinite(predicted_mean))
                or not np.all(np.isfinite(innovation_covariance))
            ):
                raise ValueError(
                    "Predicted measurement moments must be finite"
                )

            # One factorization for this track, shared by all detections.
            L = np.linalg.cholesky(innovation_covariance)

            residuals = np.empty(
                (len(measurements), self.measurement_dim),
                dtype=float,
            )

            for j, measurement in enumerate(measurements):
                value = track.measurement_model.validate_measurement(
                    measurement.value
                )
                residual = np.asarray(
                    track.measurement_model.residual(
                        value,
                        predicted_mean,
                    ),
                    dtype=float,
                )

                if residual.shape != (self.measurement_dim,):
                    raise ValueError(
                        "Measurement residual has incompatible shape"
                    )

                if not np.all(np.isfinite(residual)):
                    raise ValueError(
                        "Measurement residual must contain finite values"
                    )

                residuals[j] = residual

            # Columns correspond to detections.
            whitened = np.linalg.solve(L, residuals.T)
            squared_distances = np.sum(whitened**2, axis=0)

            if (
                not np.all(np.isfinite(squared_distances))
                or np.any(squared_distances < 0)
            ):
                raise ValueError(
                    "Squared Mahalanobis distances must be "
                    "finite and nonnegative"
                )

            distances[i] = squared_distances
            gate[i] = squared_distances <= self.gate_threshold

        return distances, gate