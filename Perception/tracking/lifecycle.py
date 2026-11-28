from dataclasses import dataclass
from enum import Enum, auto
from numbers import Integral
import math


class TrackStatus(Enum):
    TENTATIVE = auto()
    CONFIRMED = auto()
    DELETED = auto()


@dataclass(frozen=True)
class LifecycleConfig:
    confirmation_hits: int = 3
    confirmation_opportunities: int = 5
    hit_probability_threshold: float = 0.7
    deletion_misses: int = 5

    def __post_init__(self):
        integer_fields = (
            "confirmation_hits",
            "confirmation_opportunities",
            "deletion_misses",
        )

        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be positive")

        if self.confirmation_hits > self.confirmation_opportunities:
            raise ValueError(
                "confirmation_hits cannot exceed confirmation_opportunities"
            )

        threshold = self.hit_probability_threshold
        if (
            isinstance(threshold, bool)
            or not math.isfinite(threshold)
            or not 0.0 < threshold <= 1.0
        ):
            raise ValueError(
                "hit_probability_threshold must be finite and in (0, 1]"
            )


@dataclass
class LifecycleState:
    status: TrackStatus = TrackStatus.TENTATIVE
    confirmation_hits: int = 1
    confirmation_opportunities: int = 1
    consecutive_misses: int = 0
    association_support: float = 1.0
    last_supported_time: float = 0.0
    last_processed_time: float = 0.0
    supported_this_opportunity: bool = False


class CountingLifecycle:
    """Initiation-included fixed N/M trial and confirmed-track miss deletion."""

    def __init__(self, config=None):
        self.config = config if config is not None else LifecycleConfig()

    @staticmethod
    def _time(value):
        if isinstance(value, bool):
            raise ValueError("timestamp must be finite")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("timestamp must be finite")
        return value

    def initialize(self, timestamp):
        """Birth counts as the first hit and first opportunity."""
        timestamp = self._time(timestamp)

        state = LifecycleState(
            last_supported_time=timestamp,
            last_processed_time=timestamp,
            supported_this_opportunity=True,
        )
        self._evaluate(state)
        return state

    def observe(
        self,
        state,
        *,
        timestamp,
        association_support,
        detection_opportunity=True,
    ):
        """Record exactly one outcome per strictly ordered sensor scan.

        This baseline assumes one lifecycle call per scan timestamp.
        It does not predict or update the estimator.
        """
        if state.status is TrackStatus.DELETED:
            raise ValueError("Cannot update a deleted track")

        timestamp = self._time(timestamp)
        if timestamp <= state.last_processed_time:
            raise ValueError(
                "Lifecycle timestamps must be strictly increasing; "
                "duplicate and out-of-order outcomes are not allowed"
            )

        if not isinstance(detection_opportunity, bool):
            raise ValueError("detection_opportunity must be bool")

        if isinstance(association_support, bool):
            raise ValueError("association_support must be a probability")

        support = float(association_support)
        if not math.isfinite(support) or not 0.0 <= support <= 1.0:
            raise ValueError("association_support must be in [0, 1]")

        if not detection_opportunity and support != 0.0:
            raise ValueError(
                "An unavailable opportunity must have zero association support"
            )

        # Commit only after validating the complete outcome.
        state.last_processed_time = timestamp
        state.association_support = support
        state.supported_this_opportunity = (
            detection_opportunity
            and support >= self.config.hit_probability_threshold
        )

        if not detection_opportunity:
            return state.status

        hit = state.supported_this_opportunity

        if state.status is TrackStatus.TENTATIVE:
            state.confirmation_opportunities += 1
            state.confirmation_hits += int(hit)

        if hit:
            state.consecutive_misses = 0
            state.last_supported_time = timestamp
        else:
            state.consecutive_misses += 1

        self._evaluate(state)
        return state.status


    def support_age(self, state, timestamp):
        """Elapsed time since the latest threshold-qualified support."""
        timestamp = self._time(timestamp)

        if timestamp < state.last_processed_time:
            raise ValueError("Cannot evaluate support age in the past")

        return timestamp - state.last_supported_time


    def _evaluate(self, state):
        if state.status is TrackStatus.TENTATIVE:
            hits = state.confirmation_hits
            elapsed = state.confirmation_opportunities
            required = self.config.confirmation_hits
            budget = self.config.confirmation_opportunities

            if hits >= required:
                state.status = TrackStatus.CONFIRMED
            elif hits + (budget - elapsed) < required:
                state.status = TrackStatus.DELETED

        elif state.status is TrackStatus.CONFIRMED:
            if state.consecutive_misses >= self.config.deletion_misses:
                state.status = TrackStatus.DELETED


if __name__ == "__main__":
    policy = CountingLifecycle()

    # Birth counts as the first hit: (1).
    state = policy.initialize(timestamp=0.0)
    assert state.status is TrackStatus.TENTATIVE

    # Second qualifying hit: (1, 1).
    policy.observe(
        state,
        timestamp=0.1,
        association_support=0.9,
    )
    assert state.status is TrackStatus.TENTATIVE

    # Third qualifying hit: (1, 1, 1) -> early confirmation.
    policy.observe(
        state,
        timestamp=0.2,
        association_support=0.8,
    )
    assert state.status is TrackStatus.CONFIRMED
    print("Confirmation passed.")

    # Four misses: retain the confirmed track.
    for step in range(1, 5):
        policy.observe(
            state,
            timestamp=0.2 + step * 0.1,
            association_support=0.1,
        )
        assert state.status is TrackStatus.CONFIRMED

    # Unavailable sensing does not increment misses.
    policy.observe(
        state,
        timestamp=0.65,
        association_support=0.0,
        detection_opportunity=False,
    )
    assert state.consecutive_misses == 4
    print("Unavailable-scan handling passed.")

    # A qualifying hit resets the counter.
    policy.observe(
        state,
        timestamp=0.7,
        association_support=0.95,
    )
    assert state.consecutive_misses == 0
    assert state.last_supported_time == 0.7
    print("Miss-counter reset passed.")

    # Delete on exactly the fifth consecutive miss.
    for step in range(1, 6):
        policy.observe(
            state,
            timestamp=0.7 + step * 0.1,
            association_support=0.0,
        )
        expected = (
            TrackStatus.DELETED
            if step == 5
            else TrackStatus.CONFIRMED
        )
        assert state.status is expected
    print("Confirmed-track deletion passed.")

    # (1, 0, 0, 0): at most two hits are now possible in five.
    rejected = policy.initialize(timestamp=0.0)

    for step in range(1, 4):
        policy.observe(
            rejected,
            timestamp=step * 0.1,
            association_support=0.0,
        )
        expected = (
            TrackStatus.DELETED
            if step == 3
            else TrackStatus.TENTATIVE
        )
        assert rejected.status is expected
    print("Early tentative rejection passed.")

    print("All lifecycle checks passed.")


    # Threshold is inclusive; confirmation can occur on the final opportunity.
    boundary_policy = CountingLifecycle(
        LifecycleConfig(
            confirmation_hits=3,
            confirmation_opportunities=5,
        )
    )
    boundary = boundary_policy.initialize(0.0)

    for timestamp, support in (
        (0.1, 0.0),
        (0.2, 0.7),
        (0.3, 0.0),
    ):
        boundary_policy.observe(
            boundary,
            timestamp=timestamp,
            association_support=support,
        )
        assert boundary.status is TrackStatus.TENTATIVE

    boundary_policy.observe(
        boundary,
        timestamp=0.4,
        association_support=0.7,
    )
    assert boundary.status is TrackStatus.CONFIRMED
    assert boundary.supported_this_opportunity
    print("Threshold and final-opportunity confirmation passed.")

    # Reject duplicate and out-of-order calls without changing state.
    before = vars(boundary).copy()

    for invalid_time in (0.4, 0.35):
        try:
            boundary_policy.observe(
                boundary,
                timestamp=invalid_time,
                association_support=0.9,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid timestamp was accepted")

        assert vars(boundary) == before

    print("Timestamp protection passed.")

    # Unavailable sensing advances time, but not evidence counters.
    before_hits = boundary.confirmation_hits
    before_opportunities = boundary.confirmation_opportunities
    before_misses = boundary.consecutive_misses

    boundary_policy.observe(
        boundary,
        timestamp=0.5,
        association_support=0.0,
        detection_opportunity=False,
    )

    assert boundary.last_processed_time == 0.5
    assert boundary.last_supported_time == 0.4
    assert not boundary.supported_this_opportunity
    assert boundary.confirmation_hits == before_hits
    assert boundary.confirmation_opportunities == before_opportunities
    assert boundary.consecutive_misses == before_misses
    assert math.isclose(
        boundary_policy.support_age(boundary, 0.5),
        0.1,
    )
    print("Support-age bookkeeping passed.")

    # N=1 confirms immediately at birth.
    immediate_policy = CountingLifecycle(
        LifecycleConfig(
            confirmation_hits=1,
            confirmation_opportunities=5,
        )
    )
    assert (
        immediate_policy.initialize(0.0).status
        is TrackStatus.CONFIRMED
    )
    print("Immediate confirmation passed.")