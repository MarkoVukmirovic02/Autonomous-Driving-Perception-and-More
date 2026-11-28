
import numpy as np
from scipy.special import logsumexp
from copy import deepcopy



def pda_probabilities(
    log_likelihoods,
    *,
    detection_probability,
    gate_probability,
    clutter_intensity,
):
    if not np.isfinite(detection_probability) or not (
        0 < detection_probability < 1
    ):
        raise ValueError("detection_probability must be between 0 and 1")

    if not np.isfinite(gate_probability) or not (
        0 < gate_probability <= 1
    ):
        raise ValueError("gate_probability must be in (0, 1]")

    log_likelihoods = np.asarray(log_likelihoods, dtype=float)

    if log_likelihoods.ndim != 1:
        raise ValueError("log_likelihoods must be one-dimensional")

    if np.any(np.isnan(log_likelihoods)) or np.any(
        np.isposinf(log_likelihoods)
    ):
        raise ValueError("log_likelihoods cannot contain NaN or positive infinity")

    if not np.isfinite(clutter_intensity) or clutter_intensity <= 0:
        raise ValueError("clutter_intensity must be finite and positive")

    #Logweights

    s = np.empty(log_likelihoods.size + 1)

    s[0] = np.log1p(-detection_probability * gate_probability)

    for j, log_q in enumerate(log_likelihoods, start=1):
        s[j] = (
            np.log(detection_probability)
            + log_q
            - np.log(clutter_intensity)
    )

    logD = logsumexp(s)
    beta = np.exp(s - logD)

    return beta

def combine_gaussian_components(
    probabilities,
    means,
    covariances,
):

    probabilities = np.asarray(probabilities, dtype=float)
    means = np.asarray(means, dtype=float)
    covariances = np.asarray(covariances, dtype=float)

    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("probabilities must be a nonempty one-dimensional array")

    number_of_components = probabilities.size

    if means.ndim != 2 or means.shape[0] != number_of_components:
        raise ValueError("means must have shape (components, state_dimension)")

    state_dimension = means.shape[1]

    if state_dimension == 0:
        raise ValueError("state_dimension must be positive")

    if covariances.shape != (
        number_of_components,
        state_dimension,
        state_dimension,
    ):
        raise ValueError("covariances have incompatible shape")

    for name, values in (
        ("probabilities", probabilities),
        ("means", means),
        ("covariances", covariances),
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain finite values")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must be in [0, 1]")

    if not np.isclose(probabilities.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("probabilities must sum to one")

    updated_mean = np.zeros(state_dimension)

    for j in range(number_of_components):
        # Add this component's weighted mean.
        updated_mean+=probabilities[j]*means[j]


    updated_covariance = np.zeros((state_dimension, state_dimension))

    for j in range(number_of_components):
        # Calculate this component's deviation from updated_mean.
        delta=means[j]-updated_mean

        # Add its weighted covariance AND mean-spread contribution.
        updated_covariance+=probabilities[j]*(covariances[j]+ np.outer(delta,delta))



    return updated_mean, updated_covariance


def association_components(predicted_filter, measurements):
    """Build conditional states from already-gated measurements."""

    # 1. Read the shared prediction.
    prediction = predicted_filter.state_snapshot()

    # 2. Component zero represents no retained target detection.
    means = [prediction.x.copy()]
    covariances = [prediction.P.copy()]

    # 3. Build one independent update for each candidate.
    for measurement in measurements:
        candidate_filter = deepcopy(predicted_filter)

        candidate_filter.update(
            measurement.value,
            R=measurement.covariance,
        )

        updated_state = candidate_filter.state_snapshot()

        means.append(updated_state.x.copy())
        covariances.append(updated_state.P.copy())

    return np.asarray(means), np.asarray(covariances)

def pda_update(
    predicted_filter,
    measurements,
    *,
    detection_probability,
    gate_probability,
    clutter_intensity,
):
    """Update an already-predicted Euclidean-state filter using gated detections."""
    measurements = tuple(measurements)

    # 1. Evaluate each already-gated detection against the SAME prediction.
    log_likelihoods = [
        predicted_filter.innovation_diagnostics(
            measurement.value,
            R=measurement.covariance,
        ).log_likelihood
        for measurement in measurements
    ]

    # 2. Calculate association probabilities.
    beta = pda_probabilities(
        log_likelihoods,
        detection_probability=detection_probability,
        gate_probability=gate_probability,
        clutter_intensity=clutter_intensity,
    )

    # 3. Build hypothetical updated states, null component first.
    means, covariances = association_components(
        predicted_filter,
        measurements,
    )

    # 4. Combine them.
    updated_mean, updated_covariance = combine_gaussian_components(
        beta,
        means,
        covariances,
    )

    # 5. Commit the combined result once.
    predicted_filter.replace_state(updated_mean, updated_covariance)


    return beta








if __name__ == "__main__":
    beta = pda_probabilities(
        np.log([0.08, 0.02]),
        detection_probability=0.9,
        gate_probability=0.99,
        clutter_intensity=0.01,
    )

    expected = np.array([0.109, 7.2, 1.8]) / 9.109
    np.testing.assert_allclose(beta, expected)

    empty = pda_probabilities(
        [],
        detection_probability=0.9,
        gate_probability=0.99,
        clutter_intensity=0.01,
    )
    np.testing.assert_allclose(empty, [1.0])

    zero_likelihood = pda_probabilities(
        [-np.inf, -np.inf],
        detection_probability=0.9,
        gate_probability=0.99,
        clutter_intensity=0.01,
    )
    np.testing.assert_allclose(zero_likelihood, [1.0, 0.0, 0.0])

    print("Association probabilities:", beta)
    print("PDA probability checks passed.")

    # Opposite candidate updates: unchanged mean, nonzero spread.
    mean, covariance = combine_gaussian_components(
        probabilities=[0.1, 0.45, 0.45],
        means=[[0.0], [-1.6], [1.6]],
        covariances=[[[4.0]], [[0.8]], [[0.8]]],
    )

    np.testing.assert_allclose(mean, [0.0], atol=1e-12)
    np.testing.assert_allclose(covariance, [[3.424]])

    # Certain null event: retain the predicted component.
    mean, covariance = combine_gaussian_components(
        probabilities=[1.0, 0.0],
        means=[[10.0], [12.0]],
        covariances=[[[4.0]], [[0.8]]],
    )

    np.testing.assert_allclose(mean, [10.0])
    np.testing.assert_allclose(covariance, [[4.0]])

    # Certain positive association: retain its conditional update.
    mean, covariance = combine_gaussian_components(
        probabilities=[0.0, 1.0],
        means=[[10.0], [12.0]],
        covariances=[[[4.0]], [[0.8]]],
    )

    np.testing.assert_allclose(mean, [12.0])
    np.testing.assert_allclose(covariance, [[0.8]])

    print("Gaussian mixture checks passed.")