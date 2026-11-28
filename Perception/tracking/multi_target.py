from copy import deepcopy
from dataclasses import dataclass
import math
from .birth import select_birth_measurements
import numpy as np

from .jpda import imm_jpda_update
from .lifecycle import CountingLifecycle, TrackStatus
from .managed_track import ManagedTrack


@dataclass(frozen=True)
class TrackOutput:
    id: int
    timestamp_s: float
    state: object
    association_support: float
    supported_this_opportunity: bool
    support_age: float


@dataclass(frozen=True)
class StepResult:
    outputs: tuple
    row_track_ids: tuple
    beta: np.ndarray
    validation: np.ndarray
    deleted_ids: tuple
    born_ids: tuple = ()

def association_components(validation):
    """Return connected track/measurement groups in the validation graph.

    Tracks with no validated measurements form individual null-only groups.
    Measurements with no validated tracks remain available for birth.
    """
    validation = np.asarray(validation)

    if validation.ndim != 2 or validation.dtype != np.bool_:
        raise ValueError("validation must be a 2D boolean array")

    remaining = set(range(validation.shape[0]))
    components = []

    while remaining:
        start = min(remaining)
        remaining.remove(start)

        track_indices = {start}
        measurement_indices = set()
        pending = [start]

        while pending:
            i = pending.pop()

            for j in np.flatnonzero(validation[i]):
                j = int(j)
                if j in measurement_indices:
                    continue

                measurement_indices.add(j)

                for neighbor in np.flatnonzero(validation[:, j]):
                    neighbor = int(neighbor)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        track_indices.add(neighbor)
                        pending.append(neighbor)

        components.append((
            tuple(sorted(track_indices)),
            tuple(sorted(measurement_indices)),
        ))

    return tuple(components)


def component_imm_jpda_update(
    banks,
    measurements,
    validation,
    *,
    detection_probability,
    clutter_intensity,
):
    """Compute exact component-wise JPDA marginals and update IMM banks."""
    beta = np.zeros((len(banks), len(measurements) + 1))
    beta[:, 0] = 1.0

    for track_indices, measurement_indices in association_components(
        validation
    ):
        if not measurement_indices:
            # Null-only component: retain the already predicted bank.
            continue

        local_gate = validation[np.ix_(
            track_indices, measurement_indices
        )]

        local_beta, _, _ = imm_jpda_update(
            [banks[i] for i in track_indices],
            [measurements[j] for j in measurement_indices],
            local_gate,
            detection_probability=detection_probability,
            clutter_intensity=clutter_intensity,
        )

        for local_i, global_i in enumerate(track_indices):
            beta[global_i, 0] = local_beta[local_i, 0]

            for local_j, global_j in enumerate(measurement_indices):
                beta[global_i, global_j + 1] = (
                    local_beta[local_i, local_j + 1]
                )

    return beta


class JPDATracker:
    """Single-sensor, strictly ordered scan coordinator.

    Births are added explicitly through add_track() in this first version.
    Each estimator must be an independent IMM bank.
    """

    def __init__(
        self,
        *,
        gating,
        detection_probability,
        clutter_intensity,
        lifecycle_policy=None,
        birth_pool=None,
        birth_initializer=None,
        birth_external_threshold=0.9,
    ):
        pd = float(detection_probability)
        kappa = float(clutter_intensity)

        if not math.isfinite(pd) or not 0.0 < pd < 1.0:
            raise ValueError("detection_probability must be in (0, 1)")
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError("clutter_intensity must be positive")

        if (birth_pool is None) != (birth_initializer is None):
            raise ValueError(
                "Supply birth_pool and birth_initializer together"
            )

        if birth_initializer is not None and not callable(birth_initializer):
            raise ValueError("birth_initializer must be callable")

        if isinstance(birth_external_threshold, bool):
            raise ValueError(
                "birth_external_threshold must be in (0, 1]"
            )

        threshold = float(birth_external_threshold)
        if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
            raise ValueError(
                "birth_external_threshold must be in (0, 1]"
            )

        self.gating = gating
        self.detection_probability = pd
        self.clutter_intensity = kappa
        self.policy = (
            lifecycle_policy
            if lifecycle_policy is not None
            else CountingLifecycle()
        )

        self.birth_pool = birth_pool
        self.birth_initializer = birth_initializer
        self.birth_external_threshold = threshold

        self.tracks = []
        self.deleted_tracks = []
        self._next_id = 0
        self._last_scan_time = None
        self._failed = False



    @staticmethod
    def _time(value):
        if isinstance(value, bool):
            raise ValueError("timestamp must be finite")

        value = float(value)
        if not math.isfinite(value):
            raise ValueError("timestamp must be finite")

        return value

    def add_track(self, estimator, *, timestamp):
        """Register an estimator already initialized from birth evidence."""
        if self._failed:
            raise RuntimeError("Tracker failed; reconstruct it before reuse")

        timestamp = self._time(timestamp)

        if (
            self._last_scan_time is not None
            and timestamp != self._last_scan_time
        ):
            raise ValueError(
                "After processing begins, add tracks at the latest scan time"
            )

        for track in self.tracks:
            if track.estimator is estimator:
                raise ValueError("Tracks must not share an IMM bank")

        track = ManagedTrack.initialize(
            track_id=self._next_id,
            estimator=estimator,
            timestamp=timestamp,
            policy=self.policy,
        )

        self._next_id += 1
        self.tracks.append(track)
        return track.id

    def step(
        self,
        measurements,
        *,
        timestamp,
        detection_opportunity=True,
        birth_measurements=None,
        birth_allowed=None,
    ):
        if self._failed:
            raise RuntimeError("Tracker failed; reconstruct it before reuse")

        timestamp = self._time(timestamp)
        measurements = tuple(measurements)

        if not isinstance(detection_opportunity, bool):
            raise ValueError("detection_opportunity must be bool")

        if not detection_opportunity and measurements:
            raise ValueError(
                "Unavailable observations cannot contain measurements"
            )

        if (
            self._last_scan_time is not None
            and timestamp <= self._last_scan_time
        ):
            raise ValueError("Scan timestamps must be strictly increasing")

        active = list(self.tracks)

        for track in active:
            if timestamp <= track.lifecycle.last_processed_time:
                raise ValueError(
                    "Scan must follow each track's latest lifecycle outcome"
                )
            if timestamp < track.state_time:
                raise ValueError("Scan precedes a track's state timestamp")

        # This baseline requires timestamped, synchronous measurements.
        for measurement in measurements:
            if measurement.timestamp_s != timestamp:
                raise ValueError(
                    "Every measurement timestamp must equal the scan timestamp"
                )
        # Optional alternative representation of the same detections.
        # Index j must refer to the same detection in both collections.
        birth_view = (
            measurements
            if birth_measurements is None
            else tuple(birth_measurements)
        )

        if len(birth_view) != len(measurements):
            raise ValueError(
                "Birth and association measurements must have equal lengths"
            )

        for measurement in birth_view:
            if measurement.timestamp_s != timestamp:
                raise ValueError(
                    "Every birth measurement must match the scan timestamp"
                )

        row_ids = tuple(track.id for track in active)


        if birth_allowed is None:
            birth_mask = np.ones(len(measurements), dtype=bool)
        else:
            birth_mask = np.asarray(birth_allowed)

            if (
                birth_mask.dtype != np.bool_
                or birth_mask.shape != (len(measurements),)
            ):
                raise ValueError(
                    "birth_allowed must be a boolean vector "
                    "with one entry per detection"
                )

            birth_mask = birth_mask.copy()



        # A failure after mutation requires reconstruction: do not silently
        # retry a partly processed scan.
        try:
            for track in active:
                track.predict_to(timestamp)

            banks = [track.estimator for track in active]

            _, validation = self.gating.validate(banks, measurements)

            if active and detection_opportunity:
                    beta = component_imm_jpda_update(
                    banks,
                    measurements,
                    validation,
                    detection_probability=self.detection_probability,
                    clutter_intensity=self.clutter_intensity,
                )
            else:
                beta = np.zeros(
                    (len(active), len(measurements) + 1),
                    dtype=float,
                )
                beta[:, 0] = 1.0

            for i, track in enumerate(active):
                support = float(np.clip(1.0 - beta[i, 0], 0.0, 1.0))

                track.record_support(
                    self.policy,
                    association_support=support,
                    detection_opportunity=detection_opportunity,
                )

            survivors = []
            deleted = []

            for track in active:
                if track.lifecycle.status is TrackStatus.DELETED:
                    deleted.append(track)
                else:
                    survivors.append(track)

            self.tracks = survivors
            self.deleted_tracks.extend(deleted)
            self._last_scan_time = timestamp

            born_ids = []

            if self.birth_pool is not None:
                eligible, _ = select_birth_measurements(
                    beta,
                    validation,
                    external_threshold=self.birth_external_threshold,
                )

                eligible_births = (
                    [
                        birth_view[j]
                        for j in eligible
                        if birth_mask[j]
                    ]
                    if detection_opportunity
                    else []
                )

                proposals = self.birth_pool.process(
                    eligible_births,
                    timestamp=timestamp,
                )

                for proposal in proposals:
                    estimator = self.birth_initializer(proposal)

                    track_id = self.add_track(
                        estimator,
                        timestamp=proposal.belief.timestamp_s,
                    )
                    born_ids.append(track_id)

            outputs = tuple(
                TrackOutput(
                    id=track.id,
                    timestamp_s=track.state_time,
                    state=deepcopy(track.estimator.state_snapshot()),
                    association_support=(
                        track.lifecycle.association_support
                    ),
                    supported_this_opportunity=(
                        track.lifecycle.supported_this_opportunity
                    ),
                    support_age=track.support_age(self.policy),
                )
                for track in self.tracks
                if track.lifecycle.status is TrackStatus.CONFIRMED
            )

            return StepResult(
                outputs=outputs,
                row_track_ids=row_ids,
                beta=beta.copy(),
                validation=validation.copy(),
                deleted_ids=tuple(track.id for track in deleted),
                born_ids=tuple(born_ids),
            )

        except Exception:
            self._failed = True
            raise