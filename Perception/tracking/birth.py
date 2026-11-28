from dataclasses import dataclass

import numpy as np

from .types import GaussianState, Measurement


@dataclass(frozen=True)
class TwoPositionBirth:
    """Conditional initial belief, assuming both observations share an object."""
    timestamp_s: float
    state: GaussianState


def two_position_birth(
    first: Measurement,
    second: Measurement,
    *,
    acceleration_covariance,
):
    """Initialize [px, py, vx, vy, ax, ay] at the second observation.

    Assumptions:
    - Cartesian position observations in the same fixed frame.
    - Independent measurement errors.
    - Exact constant velocity between observations.
    - Independent, zero-mean acceleration prior at initialization.

    Does not decide whether the observations belong to the same object.
    """
    for measurement in (first, second):
        if measurement.value.shape != (2,):
            raise ValueError("Expected a planar position measurement")
        if measurement.covariance is None:
            raise ValueError("Explicit position covariance is required")
        if measurement.timestamp_s is None:
            raise ValueError("Observation timestamps are required")
        if measurement.coordinate_frame is None:
            raise ValueError("An explicit coordinate frame is required")

    if first.coordinate_frame != second.coordinate_frame:
        raise ValueError("Observations must use the same coordinate frame")

    if first.measurement_space_identity != second.measurement_space_identity:
        raise ValueError("Measurement-space identities must agree")

    if first.sensor_id != second.sensor_id:
        raise ValueError("This baseline requires observations from one sensor")

    dt = second.timestamp_s - first.timestamp_s
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("The second observation must follow the first")

    # Reuse GaussianState covariance validation for the acceleration prior.
    acceleration_prior = GaussianState(
        x=np.zeros(2),
        P=acceleration_covariance,
    )

    R1 = first.covariance
    R2 = second.covariance

    mean = np.zeros(6)
    mean[:2] = second.value
    mean[2:4] = (second.value - first.value) / dt

    covariance = np.zeros((6, 6))
    covariance[:2, :2] = R2
    covariance[:2, 2:4] = R2 / dt
    covariance[2:4, :2] = R2 / dt
    covariance[2:4, 2:4] = (R1 + R2) / dt**2
    covariance[4:6, 4:6] = acceleration_prior.P

    return TwoPositionBirth(
        timestamp_s=second.timestamp_s,
        state=GaussianState(x=mean, P=covariance),
    )

def select_birth_measurements(
    beta,
    validation,
    *,
    external_threshold=0.9,
):
    """Return detection indices eligible for birth-candidate processing.

    beta shape:       (number_of_tracks, number_of_measurements + 1)
    validation shape: (number_of_tracks, number_of_measurements)

    Column zero of beta represents null association.

    Policy:
    - sufficiently high external-origin probability;
    - outside every existing track's validation gate.

    This selects candidates; it does not initialize tracks.
    """
    threshold = float(external_threshold)
    if (
        isinstance(external_threshold, bool)
        or not np.isfinite(threshold)
        or not 0.0 < threshold <= 1.0
    ):
        raise ValueError("external_threshold must be in (0, 1]")

    beta = np.asarray(beta, dtype=float)
    validation = np.asarray(validation)

    if validation.ndim != 2 or validation.dtype != np.bool_:
        raise ValueError("validation must be a 2D boolean array")

    n, m = validation.shape

    if beta.shape != (n, m + 1):
        raise ValueError("beta shape must match validation plus null column")

    if not np.all(np.isfinite(beta)):
        raise ValueError("beta must be finite")
    if np.any(beta < 0.0) or np.any(beta > 1.0):
        raise ValueError("beta entries must be probabilities")

    if not np.allclose(
        beta.sum(axis=1), 1.0, rtol=0, atol=1e-10
    ):
        raise ValueError("Each beta row must sum to one")

    positive = beta[:, 1:]

    if np.any(positive[~validation] > 1e-10):
        raise ValueError("Forbidden associations have positive probability")

    assigned_probability = positive.sum(axis=0)

    if np.any(assigned_probability > 1.0 + 1e-10):
        raise ValueError("Measurement association probabilities exceed one")

    external_probability = np.clip(
        1.0 - assigned_probability, 0.0, 1.0
    )

    inside_existing_gate = validation.any(axis=0)

    eligible = (
        (external_probability >= threshold)
        & ~inside_existing_gate
    )

    return np.flatnonzero(eligible), external_probability

from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class BirthProposal:
    first: Measurement
    second: Measurement
    belief: TwoPositionBirth


class TwoPositionCandidatePool:
    """Pair eligible Cartesian detections across ordered scans.

    A seed remains anchored at its original observation until paired or expired.
    The initializer must still decide whether the resulting belief is usable.
    """

    def __init__(
        self,
        *,
        max_age,
        max_speed,
        minimum_speed,
        acceleration_covariance,
        position_margin=0.0,
    ):
        parameters = {
            "max_age": max_age,
            "max_speed": max_speed,
            "minimum_speed": minimum_speed,
            "position_margin": position_margin,
        }
        for name, value in parameters.items():
            if isinstance(value, bool) or not np.isfinite(value):
                raise ValueError(f"{name} must be finite")

        if max_age <= 0 or max_speed <= 0:
            raise ValueError("max_age and max_speed must be positive")
        if minimum_speed < 0 or minimum_speed >= max_speed:
            raise ValueError("Require 0 <= minimum_speed < max_speed")
        if position_margin < 0:
            raise ValueError("position_margin cannot be negative")

        prior = GaussianState(
            x=np.zeros(2),
            P=acceleration_covariance,
        )

        self.max_age = float(max_age)
        self.max_speed = float(max_speed)
        self.minimum_speed = float(minimum_speed)
        self.position_margin = float(position_margin)
        self.acceleration_covariance = prior.P.copy()

        self._seeds = []
        self._last_time = None

    @property
    def pending_count(self):
        return len(self._seeds)

    def process(self, measurements, *, timestamp):
        """Return proposals and consume their seeds and current detections."""
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self._last_time is not None and timestamp <= self._last_time:
            raise ValueError("Candidate scans must be strictly ordered")

        measurements = tuple(measurements)

        for measurement in measurements:
            if (
                measurement.value.shape != (2,)
                or measurement.covariance is None
                or measurement.coordinate_frame is None
                or measurement.timestamp_s != timestamp
            ):
                raise ValueError(
                    "Expected timestamped Cartesian position observations "
                    "with explicit covariance and frame"
                )

        seeds = [
            seed for seed in self._seeds
            if timestamp - seed.timestamp_s <= self.max_age
        ]

        n, m = len(seeds), len(measurements)
        proposals = []
        matched_seeds = set()
        matched_measurements = set()

        if n and m:
            # Valid costs lie in [0, 1]. A dummy costs n+1, so the
            # objective prioritizes maximum pairing count, then distance.
            dummy_cost = float(n + 1)
            costs = np.full((n, m + n), np.inf)

            for i, first in enumerate(seeds):
                costs[i, m + i] = dummy_cost
                dt = timestamp - first.timestamp_s

                for j, second in enumerate(measurements):
                    if (
                        first.coordinate_frame != second.coordinate_frame
                        or first.sensor_id != second.sensor_id
                        or first.measurement_space_identity
                        != second.measurement_space_identity
                    ):
                        continue

                    displacement = np.linalg.norm(
                        second.value - first.value
                    )
                    speed = displacement / dt
                    limit = self.max_speed * dt + self.position_margin

                if (
                    displacement <= limit
                    and self.minimum_speed <= speed <= self.max_speed
                ):
                        costs[i, j] = displacement / limit

            rows, columns = linear_sum_assignment(costs)

            for i, j in zip(rows, columns):
                if j >= m:
                    continue

                belief = two_position_birth(
                    seeds[i],
                    measurements[j],
                    acceleration_covariance=(
                        self.acceleration_covariance
                    ),
                )
                proposals.append(
                    BirthProposal(seeds[i], measurements[j], belief)
                )
                matched_seeds.add(i)
                matched_measurements.add(j)

        self._seeds = [
            seed for i, seed in enumerate(seeds)
            if i not in matched_seeds
        ]
        self._seeds.extend(
            measurement
            for j, measurement in enumerate(measurements)
            if j not in matched_measurements
        )
        self._last_time = timestamp

        return tuple(proposals)


@dataclass(frozen=True)
class HistoryBirthBelief:
    timestamp_s: float
    state: GaussianState


@dataclass(frozen=True)
class HistoryBirthProposal:
    first: Measurement
    second: Measurement  # Latest observation; preserves initializer interface.
    belief: HistoryBirthBelief
    observations: tuple


def fit_position_history(observations, *, acceleration_covariance):
    """Weighted CV fit at the latest observation time.

    Assumes independent Gaussian Cartesian position errors and exact CV
    over the fitted interval. Returns belief and weighted residual sum.
    """
    observations = tuple(observations)
    if len(observations) < 2:
        raise ValueError("At least two observations are required")

    latest_time = observations[-1].timestamp_s
    blocks = []
    targets = []

    for observation in observations:
        dt = observation.timestamp_s - latest_time

        A = np.zeros((2, 4))
        A[:, :2] = np.eye(2)
        A[:, 2:4] = dt * np.eye(2)

        # Whitening preserves the full observation covariance.
        L = np.linalg.cholesky(observation.covariance)
        blocks.append(np.linalg.solve(L, A))
        targets.append(np.linalg.solve(L, observation.value))

    A = np.vstack(blocks)
    y = np.concatenate(targets)

    # QR avoids forming the normal-equation matrix.
    Q, triangular = np.linalg.qr(A, mode="reduced")
    if np.linalg.matrix_rank(triangular) < 4:
        raise ValueError("Position history does not constrain CV state")

    estimate = np.linalg.solve(triangular, Q.T @ y)
    inverse = np.linalg.solve(triangular, np.eye(4))
    covariance = inverse @ inverse.T

    residual = y - A @ estimate
    residual_score = float(residual @ residual)

    acceleration_prior = GaussianState(
        x=np.zeros(2),
        P=acceleration_covariance,
    )

    mean = np.zeros(6)
    mean[:4] = estimate

    P = np.zeros((6, 6))
    P[:4, :4] = covariance
    P[4:6, 4:6] = acceleration_prior.P

    return (
        HistoryBirthBelief(
            timestamp_s=latest_time,
            state=GaussianState(x=mean, P=P),
        ),
        residual_score,
    )


class HistoryCandidatePool:
    """One-to-one candidate association followed by multi-observation birth.

    Candidate matching uses a displacement bound and minimum-distance
    assignment. This is a birth heuristic, not JPDA or an existence filter.
    """

    def __init__(
        self,
        *,
        max_age=1.0,
        max_gap=0.25,
        min_observations=4,
        min_span=0.25,
        max_speed=40.0,
        minimum_speed=0.5,
        acceleration_covariance,
        position_margin=1.0,
        fit_probability=0.99,
    ):
        from numbers import Integral

        for name, value in (
            ("max_age", max_age),
            ("max_gap", max_gap),
            ("min_span", min_span),
            ("max_speed", max_speed),
            ("minimum_speed", minimum_speed),
            ("position_margin", position_margin),
            ("fit_probability", fit_probability),
        ):
            if isinstance(value, bool) or not np.isfinite(value):
                raise ValueError(f"{name} must be finite")

        if (
            isinstance(min_observations, bool)
            or not isinstance(min_observations, Integral)
            or min_observations < 3
        ):
            raise ValueError("min_observations must be an integer >= 3")

        if not 0 < min_span <= max_age:
            raise ValueError("Require 0 < min_span <= max_age")
        if max_gap <= 0 or max_speed <= 0:
            raise ValueError("max_gap and max_speed must be positive")
        if not 0 <= minimum_speed < max_speed:
            raise ValueError("Invalid speed interval")
        if position_margin < 0:
            raise ValueError("position_margin cannot be negative")
        if not 0 < fit_probability < 1:
            raise ValueError("fit_probability must be in (0, 1)")

        prior = GaussianState(
            x=np.zeros(2),
            P=acceleration_covariance,
        )

        self.max_age = float(max_age)
        self.max_gap = float(max_gap)
        self.min_observations = int(min_observations)
        self.min_span = float(min_span)
        self.max_speed = float(max_speed)
        self.minimum_speed = float(minimum_speed)
        self.position_margin = float(position_margin)
        self.fit_probability = float(fit_probability)
        self.acceleration_covariance = prior.P.copy()

        self._histories = []
        self._last_time = None

    @property
    def pending_count(self):
        return len(self._histories)

    @staticmethod
    def _compatible(first, second):
        return (
            first.coordinate_frame == second.coordinate_frame
            and first.sensor_id == second.sensor_id
            and first.measurement_space_identity
            == second.measurement_space_identity
        )

    def process(self, measurements, *, timestamp):
        from scipy.stats import chi2

        if isinstance(timestamp, bool):
            raise ValueError("timestamp must be finite")
        timestamp = float(timestamp)

        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self._last_time is not None and timestamp <= self._last_time:
            raise ValueError("Candidate scans must be strictly ordered")

        measurements = tuple(measurements)

        # Validate before changing pool state.
        for observation in measurements:
            if (
                observation.value.shape != (2,)
                or observation.covariance is None
                or observation.coordinate_frame is None
                or observation.timestamp_s != timestamp
            ):
                raise ValueError(
                    "Expected timestamped planar positions with "
                    "explicit covariance and frame"
                )
            np.linalg.cholesky(observation.covariance)

        histories = [
            list(history)
            for history in self._histories
            if (
                timestamp - history[0].timestamp_s <= self.max_age
                and timestamp - history[-1].timestamp_s <= self.max_gap
            )
        ]

        n, m = len(histories), len(measurements)
        matched_measurements = set()
        matched_histories = set()

        if n and m:
            # Valid real costs <= 1; prioritize pairing count, then distance.
            costs = np.full((n, m + n), np.inf)

            for i, history in enumerate(histories):
                costs[i, m + i] = n + 1.0
                last = history[-1]
                dt = timestamp - last.timestamp_s
                limit = self.max_speed * dt + self.position_margin

                for j, observation in enumerate(measurements):
                    if not self._compatible(last, observation):
                        continue

                    displacement = np.linalg.norm(
                        observation.value - last.value
                    )
                    if displacement <= limit:
                        costs[i, j] = displacement / limit

            rows, columns = linear_sum_assignment(costs)

            for i, j in zip(rows, columns):
                if j < m:
                    histories[i].append(measurements[j])
                    matched_measurements.add(int(j))
                    matched_histories.add(int(i))

        proposals = []
        retained = []

        for i, history in enumerate(histories):
            span = history[-1].timestamp_s - history[0].timestamp_s

            # Only propose on a new observation, never during an empty scan.
            ready = (
                i in matched_histories
                and len(history) >= self.min_observations
                and span >= self.min_span
            )

            if ready:
                belief, residual_score = fit_position_history(
                    history,
                    acceleration_covariance=self.acceleration_covariance,
                )
                degrees_of_freedom = 2 * len(history) - 4
                residual_limit = chi2.ppf(
                    self.fit_probability,
                    degrees_of_freedom,
                )
                speed = np.linalg.norm(belief.state.x[2:4])

                if (
                    residual_score <= residual_limit
                    and self.minimum_speed <= speed <= self.max_speed
                ):
                    proposals.append(
                        HistoryBirthProposal(
                            first=history[0],
                            second=history[-1],
                            belief=belief,
                            observations=tuple(history),
                        )
                    )
                    continue

            # Slow or inconsistent histories remain candidates until expiry.
            retained.append(history)

        # Only detections not consumed by an existing candidate create seeds.
        retained.extend(
            [observation]
            for j, observation in enumerate(measurements)
            if j not in matched_measurements
        )

        self._histories = retained
        self._last_time = timestamp

        return tuple(proposals)