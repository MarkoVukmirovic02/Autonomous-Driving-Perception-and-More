"""Estimator operations used by localization callers."""

from typing import Protocol, TYPE_CHECKING

from .types import EgoEstimate

if TYPE_CHECKING:
    from Perception.tracking.types import Measurement


class EgoEstimator(Protocol):
    """Timestamp-driven ego estimator using the shared Perception Measurement.

    Sensor IDs and measurement-space identities determine the configured input
    model. All measurement epochs use the estimator clock. Implementations
    define which frames and measurement types they accept. Prediction uses
    the motion inputs already received by the estimator.
    """

    def advance_to(self, timestamp_s: float) -> None:
        """Propagate to a nondecreasing timestamp."""

    def process(self, measurement: "Measurement") -> None:
        """Consume a timestamped observation using its configured sensor model."""

    def estimate(self) -> EgoEstimate:
        """Return a detached estimate at the current estimator epoch."""
