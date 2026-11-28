"""Controlled CV–PDA integration and optimized-gating checks."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from Perception.experiments.imm_setup import build_imm
from Perception.tracking.gating import Gating
from Perception.tracking.pda import (
    association_components,
    combine_gaussian_components,
    pda_probabilities,
    pda_update,
)


def build_cv_filter():
    """Extract the existing Cartesian CV filter without running IMM."""
    setup = build_imm()
    cv_filter = deepcopy(setup.filters[0].filter)

    initial = cv_filter.state_snapshot()
    if initial.x.shape != (4,):
        raise ValueError(
            "Expected the four-dimensional Cartesian CV filter"
        )

    return cv_filter


def assert_valid_covariance(covariance):
    np.testing.assert_allclose(
        covariance,
        covariance.T,
        rtol=0,
        atol=1e-10,
    )

    eigenvalues = np.linalg.eigvalsh(covariance)
    assert eigenvalues.min() >= -1e-10, eigenvalues


def check_gating_agreement(gating, predicted_filter, measurements):
    """Compare distances and gate decisions without changing the belief."""
    before = predicted_filter.state_snapshot()

    reference_distances, reference_gate = gating.validate(
        [predicted_filter],
        measurements,
    )
    fast_distances, fast_gate = gating.validate_shared_covariance(
        [predicted_filter],
        measurements,
    )

    np.testing.assert_allclose(
        fast_distances,
        reference_distances,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(fast_gate, reference_gate)

    after = predicted_filter.state_snapshot()
    np.testing.assert_array_equal(after.x, before.x)
    np.testing.assert_array_equal(after.P, before.P)

    return reference_distances, reference_gate


def main():
    predicted_filter = build_cv_filter()
    predicted_filter.predict(dt=0.2)

    prior = predicted_filter.state_snapshot()

    R = np.diag([0.7**2, 0.7**2])
    prediction = predicted_filter.measurement_prediction(R=R)

    measurements = [
        SimpleNamespace(
            value=prediction.mean + np.array([0.5, 0.0]),
            covariance=R.copy(),
        ),
        SimpleNamespace(
            value=prediction.mean + np.array([-0.5, 0.0]),
            covariance=R.copy(),
        ),
    ]

    gating = Gating(
        gate_probability=0.99,
        measurement_dim=2,
    )

    # 1. Compare gating for the two controlled candidates.
    distances, validation = check_gating_agreement(
        gating,
        predicted_filter,
        measurements,
    )

    assert validation.shape == (1, 2)
    assert np.all(validation), (
        f"Controlled candidates unexpectedly outside gate: {distances}"
    )

    print("Optimized gating agrees with reference gating.")

    # 2. Compare gating for a larger mix of near and far detections.
    rng = np.random.default_rng(42)
    L = np.linalg.cholesky(prediction.covariance)
    offsets = rng.normal(size=(500, 2)) * 4.0

    test_measurements = [
        SimpleNamespace(
            value=prediction.mean + L @ offset,
            covariance=R.copy(),
        )
        for offset in offsets
    ]

    _, random_gate = check_gating_agreement(
        gating,
        predicted_filter,
        test_measurements,
    )

    assert np.any(random_gate)
    assert np.any(~random_gate)

    print("500-candidate gating comparison passed; belief unchanged.")

    # 3. Check empty-input gating.
    empty_distances, empty_gate = check_gating_agreement(
        gating,
        predicted_filter,
        [],
    )

    assert empty_distances.shape == (1, 0)
    assert empty_gate.shape == (1, 0)

    print("Empty-input gating comparison passed.")

    # 4. Construct association-conditioned states.
    means, covariances = association_components(
        predicted_filter,
        measurements,
    )

    after = predicted_filter.state_snapshot()
    np.testing.assert_array_equal(after.x, prior.x)
    np.testing.assert_array_equal(after.P, prior.P)

    assert means.shape == (3, prior.x.size)
    assert covariances.shape == (3, prior.x.size, prior.x.size)

    np.testing.assert_array_equal(means[0], prior.x)
    np.testing.assert_array_equal(covariances[0], prior.P)

    print("Component construction preserved the predicted belief.")

    # 5. Compare positive components with ordinary Kalman updates.
    for index, measurement in enumerate(measurements, start=1):
        reference = deepcopy(predicted_filter)
        reference.update(
            measurement.value,
            R=measurement.covariance,
        )
        reference_state = reference.state_snapshot()

        np.testing.assert_allclose(means[index], reference_state.x)
        np.testing.assert_allclose(
            covariances[index],
            reference_state.P,
        )

    print("Candidate components match ordinary Kalman updates.")

    # 6. Explicitly calculate the expected PDA combination.
    log_likelihoods = [
        predicted_filter.innovation_diagnostics(
            measurement.value,
            R=measurement.covariance,
        ).log_likelihood
        for measurement in measurements
    ]

    expected_beta = pda_probabilities(
        log_likelihoods,
        detection_probability=0.9,
        gate_probability=gating.gate_probability,
        clutter_intensity=0.01,
    )

    expected_mean, expected_covariance = combine_gaussian_components(
        expected_beta,
        means,
        covariances,
    )

    np.testing.assert_allclose(
        expected_beta[1],
        expected_beta[2],
    )

    # Opposite corrections cancel in the mean.
    np.testing.assert_allclose(
        expected_mean,
        prior.x,
        rtol=0,
        atol=1e-10,
    )

    # Their disagreement still contributes covariance.
    within_covariance = np.sum(
        expected_beta[:, None, None] * covariances,
        axis=0,
    )
    between_covariance = expected_covariance - within_covariance

    assert np.trace(between_covariance) > 0
    assert_valid_covariance(expected_covariance)

    print(
        "Symmetric candidates cancel in mean "
        "but retain covariance spread."
    )

    # 7. Verify the connected PDA update.
    updated_filter = deepcopy(predicted_filter)

    # Generator input checks that pda_update materializes measurements.
    actual_beta = pda_update(
        updated_filter,
        (measurement for measurement in measurements),
        detection_probability=0.9,
        gate_probability=gating.gate_probability,
        clutter_intensity=0.01,
    )

    posterior = updated_filter.state_snapshot()

    np.testing.assert_allclose(actual_beta, expected_beta)
    np.testing.assert_allclose(posterior.x, expected_mean)
    np.testing.assert_allclose(posterior.P, expected_covariance)
    assert_valid_covariance(posterior.P)

    print(
        "Connected PDA update matches explicit component combination."
    )

    # 8. Empty gate preserves the prediction-only null component.
    empty_filter = deepcopy(predicted_filter)

    empty_beta = pda_update(
        empty_filter,
        [],
        detection_probability=0.9,
        gate_probability=gating.gate_probability,
        clutter_intensity=0.01,
    )

    empty_state = empty_filter.state_snapshot()

    np.testing.assert_allclose(empty_beta, [1.0])
    np.testing.assert_array_equal(empty_state.x, prior.x)
    np.testing.assert_array_equal(empty_state.P, prior.P)

    print("Empty-gate PDA check passed.")

    # The shared prediction must remain unchanged throughout.
    final_prior = predicted_filter.state_snapshot()
    np.testing.assert_array_equal(final_prior.x, prior.x)
    np.testing.assert_array_equal(final_prior.P, prior.P)

    print("\nAssociation probabilities:", actual_beta)
    print("Updated state:", posterior.x)
    print("Updated covariance diagonal:", np.diag(posterior.P))
    print("\nAll CV–PDA integration checks passed.")


if __name__ == "__main__":
    main()