"""Controlled integration checks for JPDA with two existing CV filters."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from Perception.experiments.pda_cv_check import build_cv_filter
from Perception.tracking.gating import Gating
from Perception.tracking.jpda import (
    jpda_probabilities,
    jpda_update,
)


PD = 0.9
KAPPA = 0.01
R = np.diag([0.7**2, 0.7**2])


def build_predictions():
    """Create two distinct, already-predicted CV filters."""
    filters = []

    for position in (-0.5, 0.5):
        tracker = build_cv_filter()
        tracker.replace_state(
            np.array([position, 0.0, 8.0, 0.0]),
            np.diag([1.0, 1.0, 0.5, 0.5]),
        )
        tracker.predict(dt=0.2)
        filters.append(tracker)

    return filters


def assert_valid_covariance(covariance):
    assert np.all(np.isfinite(covariance))
    np.testing.assert_allclose(
        covariance,
        covariance.T,
        rtol=0,
        atol=1e-10,
    )
    assert np.linalg.eigvalsh(covariance).min() >= -1e-10


def assert_same_states(filters, snapshots):
    for tracker, expected in zip(filters, snapshots):
        actual = tracker.state_snapshot()
        np.testing.assert_array_equal(actual.x, expected.x)
        np.testing.assert_array_equal(actual.P, expected.P)


def explicit_posterior(predicted_filter, measurements, weights):
    """Combine ordinary updates independently of the PDA helpers."""
    prediction = predicted_filter.state_snapshot()
    means = [prediction.x.copy()]
    covariances = [prediction.P.copy()]

    for measurement in measurements:
        candidate = deepcopy(predicted_filter)
        candidate.update(
            measurement.value,
            R=measurement.covariance,
        )
        state = candidate.state_snapshot()
        means.append(state.x.copy())
        covariances.append(state.P.copy())

    means = np.asarray(means)
    covariances = np.asarray(covariances)

    mean = np.sum(weights[:, None] * means, axis=0)

    covariance = np.zeros_like(prediction.P)
    for weight, component_mean, component_covariance in zip(
        weights, means, covariances
    ):
        delta = component_mean - mean
        covariance += weight * (
            component_covariance + np.outer(delta, delta)
        )

    return mean, covariance


def main():
    predictions = build_predictions()
    priors = [tracker.state_snapshot() for tracker in predictions]

    measurement_means = [
        tracker.measurement_prediction(R=R).mean
        for tracker in predictions
    ]
    center = np.mean(measurement_means, axis=0)

    measurements = [
        SimpleNamespace(
            value=center + np.array([-0.4, 0.1]),
            covariance=R.copy(),
        ),
        SimpleNamespace(
            value=center + np.array([0.4, -0.1]),
            covariance=R.copy(),
        ),
    ]

    gating = Gating(gate_probability=0.99, measurement_dim=2)
    _, validation = gating.validate(predictions, measurements)

    assert validation.shape == (2, 2)
    assert np.all(validation), (
        "Controlled detections should lie inside both gates"
    )

    # 1. Probability calculation must preserve both predictions.
    beta, events, event_probabilities = jpda_probabilities(
        predictions,
        measurements,
        validation,
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    assert_same_states(predictions, priors)

    assert len(events) == 7
    np.testing.assert_allclose(event_probabilities.sum(), 1.0)
    np.testing.assert_allclose(beta.sum(axis=1), np.ones(2))
    assert np.all(beta >= 0)
    assert np.all(beta[:, 1:].sum(axis=0) <= 1.0 + 1e-12)

    print("Joint probabilities preserve predictions and exclusivity.")

    # 2. Calculate reference posteriors from ordinary Kalman updates.
    expected_states = [
        explicit_posterior(tracker, measurements, beta[index])
        for index, tracker in enumerate(predictions)
    ]

    updated = deepcopy(predictions)

    actual_beta, actual_events, actual_probabilities = jpda_update(
        updated,
        measurements,
        validation,
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    assert actual_events == events
    np.testing.assert_allclose(actual_beta, beta)
    np.testing.assert_allclose(
        actual_probabilities, event_probabilities
    )

    for tracker, (expected_mean, expected_covariance) in zip(
        updated, expected_states
    ):
        state = tracker.state_snapshot()
        np.testing.assert_allclose(state.x, expected_mean)
        np.testing.assert_allclose(state.P, expected_covariance)
        assert_valid_covariance(state.P)

    print("JPDA posteriors match explicit ordinary-update mixtures.")

    # 3. Reversing track order should only reverse the results.
    reversed_filters = deepcopy(predictions[::-1])

    reversed_beta, _, _ = jpda_update(
        reversed_filters,
        measurements,
        validation[::-1],
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    np.testing.assert_allclose(reversed_beta, beta[::-1])

    for tracker, reference in zip(reversed_filters, updated[::-1]):
        state = tracker.state_snapshot()
        reference_state = reference.state_snapshot()
        np.testing.assert_allclose(state.x, reference_state.x)
        np.testing.assert_allclose(state.P, reference_state.P)

    print("Reversing track order preserves corresponding posteriors.")

    # 4. Sparse validation also checks global-to-local column indexing.
    sparse_validation = np.array([
        [False, True],
        [True, False],
    ])

    sparse_filters = deepcopy(predictions)

    sparse_beta, sparse_events, _ = jpda_update(
        sparse_filters,
        measurements,
        sparse_validation,
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    assert sparse_beta[0, 1] == 0.0
    assert sparse_beta[1, 2] == 0.0
    assert all(event[0] in (0, 2) for event in sparse_events)
    assert all(event[1] in (0, 1) for event in sparse_events)

    for index, tracker in enumerate(sparse_filters):
        expected_mean, expected_covariance = explicit_posterior(
            predictions[index],
            measurements,
            sparse_beta[index],
        )
        state = tracker.state_snapshot()
        np.testing.assert_allclose(state.x, expected_mean)
        np.testing.assert_allclose(state.P, expected_covariance)
        assert_valid_covariance(state.P)

    print("Forbidden pairs and sparse component indexing checks passed.")

    # 5. Both tracks compete for one physical detection.
    shared_filters = deepcopy(predictions)

    shared_beta, shared_events, _ = jpda_update(
        shared_filters,
        measurements[:1],
        np.ones((2, 1), dtype=bool),
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    assert shared_events == [(0, 0), (0, 1), (1, 0)]
    assert shared_beta[:, 1].sum() <= 1.0 + 1e-12
    np.testing.assert_allclose(
        shared_beta.sum(axis=1), np.ones(2)
    )

    print("One shared detection cannot be assigned twice in an event.")

    # 6. No measurements: retain both predicted beliefs.
    empty_filters = deepcopy(predictions)

    empty_beta, empty_events, empty_probabilities = jpda_update(
        empty_filters,
        [],
        np.zeros((2, 0), dtype=bool),
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    np.testing.assert_allclose(empty_beta, np.ones((2, 1)))
    assert empty_events == [(0, 0)]
    np.testing.assert_allclose(empty_probabilities, [1.0])
    assert_same_states(empty_filters, priors)

    print("Empty scan retains both predictions.")

    # 7. Measurements exist, but neither track has an allowed pair.
    blocked_filters = deepcopy(predictions)

    blocked_beta, blocked_events, _ = jpda_update(
        blocked_filters,
        measurements,
        np.zeros((2, 2), dtype=bool),
        detection_probability=PD,
        clutter_intensity=KAPPA,
    )

    np.testing.assert_allclose(
        blocked_beta,
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    assert blocked_events == [(0, 0)]
    assert_same_states(blocked_filters, priors)

    print("All-forbidden pairs retain both predictions.")

    # All reference calculations must leave the originals untouched.
    assert_same_states(predictions, priors)

    print("\nAssociation marginals:\n", beta)

    for index, tracker in enumerate(updated):
        state = tracker.state_snapshot()
        print(f"\nTrack {index}")
        print("Updated state:", state.x)
        print("Covariance diagonal:", np.diag(state.P))

    print("\nAll CV–JPDA integration checks passed.")


if __name__ == "__main__":
    main()