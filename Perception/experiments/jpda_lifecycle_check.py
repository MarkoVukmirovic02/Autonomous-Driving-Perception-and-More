"""Integration checks for IMM-JPDA and counting lifecycle management.

Run:
    python3 -m Perception.experiments.jpda_lifecycle_check
"""
from copy import deepcopy

import numpy as np

from Perception.experiments.imm_setup import build_imm

from Perception.tracking.gating import Gating
from Perception.tracking.jpda import imm_jpda_update
from Perception.tracking.lifecycle import (
    CountingLifecycle,
    LifecycleConfig,
    TrackStatus,
)
from Perception.tracking.multi_target import JPDATracker
from Perception.tracking.types import Measurement


PD = 0.9
KAPPA = 0.01
R = np.diag([0.7**2, 0.7**2])
DT = 0.2

def assert_covariance(covariance):
    assert np.all(np.isfinite(covariance))
    np.testing.assert_allclose(
        covariance, covariance.T, rtol=0, atol=1e-10
    )
    assert np.linalg.eigvalsh(covariance).min() >= -1e-9


def assert_state_equal(actual, expected, angles=()):
    delta = actual.x - expected.x

    for index in angles:
        delta[index] = (
            (delta[index] + np.pi) % (2 * np.pi) - np.pi
        )

    np.testing.assert_allclose(
        delta, np.zeros_like(delta), rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        actual.P, expected.P, rtol=1e-9, atol=1e-10
    )

def assert_banks_equal(actual, expected):
    np.testing.assert_allclose(
        actual.mode_probabilities,
        expected.mode_probabilities,
        rtol=1e-10,
        atol=1e-12,
    )

    for actual_adapter, expected_adapter in zip(
        actual.filters, expected.filters
    ):
        assert_state_equal(
            actual_adapter.state_snapshot(),
            expected_adapter.state_snapshot(),
            actual_adapter.state_angle_indices,
        )
        assert_covariance(actual_adapter.state_snapshot().P)

    assert_state_equal(
        actual.state_snapshot(),
        expected.state_snapshot(),
        actual.state_angle_indices,
    )
    assert_covariance(actual.state_snapshot().P)


def make_tracker(policy):
    return JPDATracker(
        gating=Gating(gate_probability=0.99, measurement_dim=2),
        detection_probability=PD,
        clutter_intensity=KAPPA,
        lifecycle_policy=policy,
    )


def controlled_observation(bank):
    """Generate candidates near one predicted bank."""
    predicted = deepcopy(bank)
    predicted.predict(DT)

    mean = predicted.measurement_prediction(R=R).mean

    measurements = [
        Measurement(
            value=mean + offset,
            covariance=R,
            timestamp_s=DT,
        )
        for offset in (
            np.array([0.4, 0.1]),
            np.array([-0.5, -0.2]),
        )
    ]

    gate = Gating(gate_probability=0.99, measurement_dim=2)
    _, validation = gate.validate([predicted], measurements)

    beta, _, _ = imm_jpda_update(
        [predicted],
        measurements,
        validation,
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    return measurements, predicted, beta, validation


def main():
    initial = build_imm()

    measurements, reference, expected_beta, expected_gate = (
        controlled_observation(initial)
    )

    support = float(1.0 - expected_beta[0, 0])
    assert 0.0 < support < 1.0, (
        "This controlled test requires nontrivial soft support"
    )

    # Choose a threshold below the observed support to exercise confirmation.
    policy = CountingLifecycle(
        LifecycleConfig(
            confirmation_hits=2,
            confirmation_opportunities=3,
            hit_probability_threshold=support / 2.0,
            deletion_misses=3,
        )
    )

    tracker = make_tracker(policy)
    bank = deepcopy(initial)
    track_id = tracker.add_track(bank, timestamp=0.0)

    # The coordinator must reproduce exactly one manual prediction and update.
    result = tracker.step(measurements, timestamp=DT)

    assert result.row_track_ids == (track_id,)
    np.testing.assert_allclose(result.beta, expected_beta)
    np.testing.assert_array_equal(result.validation, expected_gate)
    assert_banks_equal(bank, reference)

    assert tracker.tracks[0].lifecycle.status is TrackStatus.CONFIRMED
    assert len(result.outputs) == 1
    assert result.outputs[0].id == track_id
    assert result.outputs[0].support_age == 0.0
    print("Manual IMM-JPDA equivalence and confirmation passed.")

    # Duplicate/out-of-order scan rejection must occur before mutation.
    before = deepcopy(bank)
    before_lifecycle = vars(tracker.tracks[0].lifecycle).copy()

    for invalid_time in (DT, DT / 2.0):
        try:
            tracker.step([], timestamp=invalid_time)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid scan timestamp was accepted")

        assert_banks_equal(bank, before)
        assert (
            vars(tracker.tracks[0].lifecycle)
            == before_lifecycle
        )

    print("Duplicate and out-of-order scan protection passed.")

    # Returned output must not share estimator state arrays.
    output = result.outputs[0]
    internal = bank.state_snapshot()
    assert not np.shares_memory(output.state.x, internal.x)
    assert not np.shares_memory(output.state.P, internal.P)
    print("Output snapshot isolation passed.")

    # An unavailable scan predicts once, without adding miss evidence.
    reference.predict(DT)
    result = tracker.step(
        [],
        timestamp=2 * DT,
        detection_opportunity=False,
    )

    assert_banks_equal(bank, reference)
    lifecycle = tracker.tracks[0].lifecycle
    assert lifecycle.consecutive_misses == 0
    assert not lifecycle.supported_this_opportunity
    np.testing.assert_allclose(result.beta, [[1.0]])
    assert result.outputs[0].id == track_id
    np.testing.assert_allclose(result.outputs[0].support_age, DT)
    print("Unavailable scan predicts once without counting a miss.")

    # Three valid empty scans delete on exactly the third miss.
    for miss in range(1, 4):
        reference.predict(DT)
        result = tracker.step([], timestamp=(2 + miss) * DT)

        assert_banks_equal(bank, reference)

        if miss < 3:
            assert tracker.tracks[0].id == track_id
            assert (
                tracker.tracks[0].lifecycle.consecutive_misses
                == miss
            )
            assert result.deleted_ids == ()
            assert result.outputs[0].id == track_id
        else:
            assert tracker.tracks == []
            assert result.deleted_ids == (track_id,)
            assert result.outputs == ()
            assert (
                tracker.deleted_tracks[-1].lifecycle.status
                is TrackStatus.DELETED
            )

    print("Valid-empty-scan coasting and exact deletion passed.")

    # With no active tracks, the result still has well-defined shapes.
    result = tracker.step([], timestamp=6 * DT)
    assert result.beta.shape == (0, 1)
    assert result.validation.shape == (0, 0)
    assert result.row_track_ids == ()
    assert result.outputs == ()
    print("No-track/empty-scan case passed.")

    # A new track receives a fresh ID.
    new_id = tracker.add_track(build_imm(), timestamp=6 * DT)
    assert new_id > track_id
    print("Deleted IDs are not reused.")

    # The same JPDA posterior must survive a lifecycle classification as a miss.
    weak_policy = CountingLifecycle(
        LifecycleConfig(
            confirmation_hits=3,
            confirmation_opportunities=5,
            hit_probability_threshold=(1.0 + support) / 2.0,
            deletion_misses=3,
        )
    )

    weak_tracker = make_tracker(weak_policy)
    weak_bank = deepcopy(initial)
    weak_tracker.add_track(weak_bank, timestamp=0.0)

    weak_result = weak_tracker.step(measurements, timestamp=DT)

    assert_banks_equal(weak_bank, controlled_observation(initial)[1])
    np.testing.assert_allclose(weak_result.beta, expected_beta)

    weak_state = weak_tracker.tracks[0].lifecycle
    assert weak_state.status is TrackStatus.TENTATIVE
    assert weak_state.consecutive_misses == 1
    assert not weak_state.supported_this_opportunity
    assert weak_state.last_supported_time == 0.0
    print("Below-threshold support preserves the full soft JPDA update.")

    print("\nAll IMM-JPDA lifecycle integration checks passed.")


if __name__ == "__main__":
    main()