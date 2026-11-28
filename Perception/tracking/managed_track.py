from dataclasses import dataclass
from numbers import Integral
from typing import Any
import math

from .lifecycle import (
    CountingLifecycle,
    LifecycleState,
    TrackStatus,
)


@dataclass
class ManagedTrack:
    id: int
    estimator: Any
    lifecycle: LifecycleState
    birth_time: float
    state_time: float

    def __post_init__(self):
        if (
            isinstance(self.id, bool)
            or not isinstance(self.id, Integral)
            or self.id < 0
        ):
            raise ValueError("Track ID must be a nonnegative integer")

        self.birth_time = self._time(self.birth_time)
        self.state_time = self._time(self.state_time)

        if self.state_time < self.birth_time:
            raise ValueError("state_time cannot precede birth_time")

        if self.lifecycle.last_processed_time > self.state_time:
            raise ValueError("Lifecycle time cannot exceed state_time")

    @staticmethod
    def _time(value):
        if isinstance(value, bool):
            raise ValueError("timestamp must be finite")

        value = float(value)
        if not math.isfinite(value):
            raise ValueError("timestamp must be finite")

        return value

    @classmethod
    def initialize(cls, track_id, estimator, timestamp, policy):
        """The supplied estimator already incorporates the birth evidence."""
        timestamp = cls._time(timestamp)

        return cls(
            id=track_id,
            estimator=estimator,
            lifecycle=policy.initialize(timestamp),
            birth_time=timestamp,
            state_time=timestamp,
        )

    def predict_to(self, timestamp):
        """Advance the estimator once through the elapsed interval."""
        if self.lifecycle.status is TrackStatus.DELETED:
            raise ValueError("Cannot predict a deleted track")

        timestamp = self._time(timestamp)
        dt = timestamp - self.state_time

        if dt < 0.0:
            raise ValueError("Cannot predict backward in time")

        if dt == 0.0:
            return

        self.estimator.predict(dt)
        self.state_time = timestamp

    def record_support(
        self,
        policy,
        *,
        association_support,
        detection_opportunity=True,
    ):
        """Record lifecycle evidence after the scan's JPDA update."""
        return policy.observe(
            self.lifecycle,
            timestamp=self.state_time,
            association_support=association_support,
            detection_opportunity=detection_opportunity,
        )

    def support_age(self, policy):
        return policy.support_age(self.lifecycle, self.state_time)


if __name__ == "__main__":
    class RecordingEstimator:
        def __init__(self):
            self.prediction_intervals = []

        def predict(self, dt):
            self.prediction_intervals.append(dt)

    policy = CountingLifecycle()
    estimator = RecordingEstimator()

    track = ManagedTrack.initialize(
        track_id=17,
        estimator=estimator,
        timestamp=0.0,
        policy=policy,
    )

    # Prediction changes state time, not lifecycle support.
    track.predict_to(0.1)
    assert estimator.prediction_intervals == [0.1]
    assert track.lifecycle.last_supported_time == 0.0

    # Predicting to the same time does not repeat IMM interaction.
    track.predict_to(0.1)
    assert estimator.prediction_intervals == [0.1]

    track.record_support(policy, association_support=0.9)

    track.predict_to(0.2)
    track.record_support(policy, association_support=0.9)

    assert track.lifecycle.status is TrackStatus.CONFIRMED
    assert track.id == 17

    # Missing support preserves identity and advances support age.
    track.predict_to(0.3)
    track.record_support(policy, association_support=0.0)

    assert track.id == 17
    assert track.lifecycle.status is TrackStatus.CONFIRMED
    assert math.isclose(track.support_age(policy), 0.1)

    # Backward prediction must fail without calling the estimator.
    before = list(estimator.prediction_intervals)

    try:
        track.predict_to(0.25)
    except ValueError:
        pass
    else:
        raise AssertionError("Backward prediction was accepted")

    assert estimator.prediction_intervals == before
    assert track.state_time == 0.3

    print("Managed-track checks passed.")