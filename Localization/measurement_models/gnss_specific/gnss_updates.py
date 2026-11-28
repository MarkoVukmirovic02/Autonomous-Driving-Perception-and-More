"""Timestamped horizontal GNSS updates for an EKF configured with an antenna model."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite

import numpy as np


class GnssStatus(str, Enum):
    WAITING = "waiting for GNSS"
    TRACKING = "GNSS updates accepted"
    SUSPECT = "GNSS innovation inconsistent"
    DEGRADED = "GNSS repeatedly inconsistent"
    UNAVAILABLE = "GNSS timeout"
    REACQUIRING = "GNSS reacquiring"


@dataclass(frozen=True)
class GnssDecision:
    timestamp_s: float
    accepted: bool
    status: GnssStatus
    nis: float | None
    innovation_en_m: tuple[float, float] | None
    reason: str


class GnssUpdates:
    """Fuse prepared antenna fixes and track the consistency of one GNSS stream.

    The caller propagates the EKF to the fix epoch first. A fresh instance is
    required for each estimator run. Check status at the estimator clock even
    when fixes are absent.
    """

    def __init__(self, *, timeout_s, initial_fix_s=None, nis_limit=5.99,
                 reject_count=3, recovery_count=5):
        if any(not isfinite(v) or v <= 0 for v in (timeout_s, nis_limit)):
            raise ValueError("GNSS timeout and NIS limit must be finite and positive")
        if any(type(v) is not int or v < 1 for v in (reject_count, recovery_count)):
            raise ValueError("GNSS streak thresholds must be positive integers")
        self.timeout_s = timeout_s
        self.nis_limit = nis_limit
        self.reject_count = reject_count
        self.recovery_count = recovery_count
        if initial_fix_s is not None and not isfinite(initial_fix_s):
            raise ValueError("Initial GNSS timestamp must be finite")
        self.last_fix_s = initial_fix_s
        self._status = GnssStatus.WAITING if initial_fix_s is None else GnssStatus.TRACKING
        self._streak = 0

    def status_at(self, timestamp_s):
        """Report availability using the same time base as the fix epochs."""
        if not isfinite(timestamp_s):
            raise ValueError("GNSS status timestamp must be finite")
        if self.last_fix_s is not None and timestamp_s - self.last_fix_s >= self.timeout_s:
            return GnssStatus.UNAVAILABLE
        return self._status

    def update(self, ekf, timestamp_s, position_en_m, covariance_en_m2):
        """Gate a prepared 2D antenna fix, then fuse it if consistent."""
        if not isfinite(timestamp_s):
            raise ValueError("GNSS measurement timestamp must be finite")
        if self.last_fix_s is not None and timestamp_s <= self.last_fix_s:
            return GnssDecision(timestamp_s, False, self._status, None, None,
                                "duplicate or out-of-order timestamp")
        prior_status = self.status_at(timestamp_s)
        z = np.asarray(position_en_m, dtype=float)
        R = np.asarray(covariance_en_m2, dtype=float)
        if (z.shape != (2,) or R.shape != (2, 2) or not np.all(np.isfinite(z))
                or not np.all(np.isfinite(R)) or not np.allclose(R, R.T)):
            return GnssDecision(timestamp_s, False, prior_status, None, None,
                                "invalid position or covariance")
        R = (R + R.T) * 0.5
        try:
            np.linalg.cholesky(R)
        except np.linalg.LinAlgError:
            return GnssDecision(timestamp_s, False, prior_status, None, None,
                                "GNSS covariance must be positive definite")

        prediction = ekf.predict_measurement(R=R)
        residual = z - prediction.mean
        whitened = np.linalg.solve(np.linalg.cholesky(prediction.covariance), residual)
        nis = float(whitened @ whitened)
        if not isfinite(nis):
            raise ValueError("GNSS innovation produced non-finite NIS")
        accepted = nis <= self.nis_limit
        if accepted:
            ekf.update(z, R=R)

        self.last_fix_s = timestamp_s
        if prior_status is GnssStatus.UNAVAILABLE:
            self._streak = 0
        if accepted:
            self._streak = max(0, self._streak) + 1
            if (prior_status in (GnssStatus.WAITING, GnssStatus.TRACKING)
                    or self._streak >= self.recovery_count):
                self._status = GnssStatus.TRACKING
            else:
                self._status = GnssStatus.REACQUIRING
        else:
            self._streak = min(0, self._streak) - 1
            if prior_status is GnssStatus.DEGRADED or -self._streak >= self.reject_count:
                self._status = GnssStatus.DEGRADED
            else:
                self._status = GnssStatus.SUSPECT
        return GnssDecision(
            timestamp_s, accepted, self._status, nis, tuple(map(float, residual)),
            "accepted" if accepted else "innovation exceeded NIS limit",
        )
