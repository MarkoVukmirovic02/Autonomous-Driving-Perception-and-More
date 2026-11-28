import numpy as np


def probabilistic_association_costs(
    log_likelihood,
    detection_probability,
    clutter_intensity,
):
    log_likelihood = float(log_likelihood)
    detection_probability = float(detection_probability)
    clutter_intensity = float(clutter_intensity)

    if not np.isfinite(log_likelihood):
        raise ValueError("log_likelihood must be finite")

    if (
        not np.isfinite(detection_probability)
        or not 0 < detection_probability < 1
    ):
        raise ValueError(
            "detection_probability must be finite and strictly between 0 and 1"
        )

    if (
        not np.isfinite(clutter_intensity)
        or clutter_intensity <= 0
    ):
        raise ValueError("clutter_intensity must be finite and positive")

    pair_cost = -np.log(detection_probability) - log_likelihood
    missed_track_cost = -np.log1p(-detection_probability)
    unassigned_detection_cost = -np.log(clutter_intensity)

    return pair_cost, missed_track_cost, unassigned_detection_cost


def build_probabilistic_cost_matrix(
    tracks,
    measurements,
    validation_matrix,
    detection_probabilities,
    clutter_intensities,
):
    number_of_tracks = len(tracks)
    number_of_measurements = len(measurements)

    valid = np.asarray(validation_matrix)

    pd = np.asarray(detection_probabilities, dtype=float)
    kappa = np.asarray(clutter_intensities, dtype=float)

    if valid.shape != (number_of_tracks, number_of_measurements):
        raise ValueError("validation_matrix has incorrect shape")

    if valid.dtype != np.dtype(bool):
        raise ValueError("validation_matrix must contain booleans")

    if pd.shape != (number_of_tracks,):
        raise ValueError("Provide one detection probability per track")

    if kappa.shape != (number_of_measurements,):
        raise ValueError("Provide one clutter intensity per measurement")

    if np.any(~np.isfinite(pd)) or np.any((pd <= 0) | (pd >= 1)):
        raise ValueError("Detection probabilities must be between 0 and 1")

    if np.any(~np.isfinite(kappa)) or np.any(kappa <= 0):
        raise ValueError("Clutter intensities must be finite and positive")

    pair_costs = np.full(
        (number_of_tracks, number_of_measurements),
        np.inf,
    )

    missed_track_costs = -np.log1p(-pd)
    unassigned_detection_costs = -np.log(kappa)

    for i, track in enumerate(tracks):
        for j, measurement in enumerate(measurements):
            if not valid[i, j]:
                continue

            diagnostics = track.innovation_diagnostics(
                measurement.value,
                R=measurement.covariance,
            )

            pair_cost, _, _ = probabilistic_association_costs(
                log_likelihood=diagnostics.log_likelihood,
                detection_probability=pd[i],
                clutter_intensity=kappa[j],
            )

            pair_costs[i, j] = pair_cost

    return (
        pair_costs,
        missed_track_costs,
        unassigned_detection_costs,
    )

def build_association_cost_matrix(
    tracks,
    measurements,
    validation_matrix,
    *,
    cost_policy,
    detection_probabilities=None,
    clutter_intensities=None,
    missed_track_costs=None,
    unassigned_detection_costs=None,
):
    if cost_policy == "probabilistic":
        if (
            detection_probabilities is None
            or clutter_intensities is None
        ):
            raise ValueError(
                "Probabilistic costs require detection probabilities "
                "and clutter intensities"
            )

        if (
            missed_track_costs is not None
            or unassigned_detection_costs is not None
        ):
            raise ValueError(
                "Probabilistic policy derives its own unmatched costs"
            )

        return build_probabilistic_cost_matrix(
            tracks,
            measurements,
            validation_matrix,
            detection_probabilities,
            clutter_intensities,
        )

    if cost_policy != "negative_log_likelihood":
        raise ValueError(
            "cost_policy must be 'probabilistic' "
            "or 'negative_log_likelihood'"
        )

    if (
        detection_probabilities is not None
        or clutter_intensities is not None
    ):
        raise ValueError(
            "Detection probabilities and clutter intensities "
            "belong to the probabilistic policy"
        )

    if (
        missed_track_costs is None
        or unassigned_detection_costs is None
    ):
        raise ValueError(
            "Negative-log-likelihood policy requires "
            "explicit unmatched costs"
        )

    N = len(tracks)
    M = len(measurements)

    valid = np.asarray(validation_matrix)
    miss_costs = np.asarray(missed_track_costs, dtype=float)
    unassigned_costs = np.asarray(
        unassigned_detection_costs, dtype=float
    )

    if valid.shape != (N, M):
        raise ValueError("validation_matrix has incorrect shape")

    if valid.dtype != np.dtype(bool):
        raise ValueError("validation_matrix must contain booleans")

    if miss_costs.shape != (N,):
        raise ValueError("Provide one missed-track cost per track")

    if unassigned_costs.shape != (M,):
        raise ValueError(
            "Provide one unassigned-detection cost per detection"
        )

    if not np.all(np.isfinite(miss_costs)):
        raise ValueError("Missed-track costs must be finite")

    if not np.all(np.isfinite(unassigned_costs)):
        raise ValueError("Unassigned-detection costs must be finite")

    pair_costs = np.full((N, M), np.inf)

    for i, track in enumerate(tracks):
        for j, measurement in enumerate(measurements):
            if not valid[i, j]:
                continue

            diagnostics = track.innovation_diagnostics(
                measurement.value,
                R=measurement.covariance,
            )

            log_likelihood = float(diagnostics.log_likelihood)

            if not np.isfinite(log_likelihood):
                raise ValueError(
                    f"Pair ({i}, {j}) returned a nonfinite log-likelihood"
                )

            pair_costs[i, j] = -log_likelihood

    return pair_costs, miss_costs.copy(), unassigned_costs.copy()


def build_augmented_cost_matrix(
    pair_costs,
    missed_track_costs,
    unassigned_detection_costs,
):
    pair_costs = np.asarray(pair_costs, dtype=float)
    missed_track_costs = np.asarray(
        missed_track_costs, dtype=float
    )
    unassigned_detection_costs = np.asarray(
        unassigned_detection_costs, dtype=float
    )

    if pair_costs.ndim != 2:
        raise ValueError("pair_costs must be a two-dimensional array")

    N, M = pair_costs.shape

    if missed_track_costs.shape != (N,):
        raise ValueError("Provide one missed-track cost per track")

    if unassigned_detection_costs.shape != (M,):
        raise ValueError(
            "Provide one unassigned-detection cost per detection"
        )

    if np.any(np.isnan(pair_costs)) or np.any(np.isneginf(pair_costs)):
        raise ValueError(
            "pair_costs may contain finite values or positive infinity"
        )

    if not np.all(np.isfinite(missed_track_costs)):
        raise ValueError("missed_track_costs must be finite")

    if not np.all(np.isfinite(unassigned_detection_costs)):
        raise ValueError("unassigned_detection_costs must be finite")

    C_hat = np.full((N + M, N + M), np.inf)
    C_hat[:N, :M] = pair_costs

    for i in range(N):
        C_hat[i, M + i] = missed_track_costs[i]

    for j in range(M):
        C_hat[N + j, j] = unassigned_detection_costs[j]

    C_hat[N:, M:] = 0.0

    return C_hat

if __name__ == "__main__":
    from types import SimpleNamespace

    class ExampleTrack:
        def __init__(self, likelihoods):
            self.likelihoods = likelihoods

        def innovation_diagnostics(self, z, R=None):
            detection_index = int(z[0])

            return SimpleNamespace(
                log_likelihood=np.log(
                    self.likelihoods[detection_index]
                )
            )

    tracks = [
        ExampleTrack([0.2, 0.05, 0.01]),
        ExampleTrack([0.1, 0.3, 0.02]),
    ]

    measurements = [
        SimpleNamespace(value=np.array([j]), covariance=None)
        for j in range(3)
    ]

    valid = np.array([
        [True,  False, True],
        [False, True, True],
    ])

    pair_costs, miss_costs, unassigned_costs = (
        build_association_cost_matrix(
            tracks=tracks,
            measurements=measurements,
            validation_matrix=valid,
            cost_policy="probabilistic",
            detection_probabilities=[0.9, 0.8],
            clutter_intensities=[0.01, 0.02, 0.01],
        )
    )
    nll_pairs, nll_misses, nll_unassigned = (
        build_association_cost_matrix(
            tracks,
            measurements,
            valid,
            cost_policy="negative_log_likelihood",
            missed_track_costs=[3.0, 3.0],
            unassigned_detection_costs=[2.0, 2.0, 2.0],
        )
    )

    expected_nll = np.array([
        [-np.log(0.2), np.inf, -np.log(0.01)],
        [np.inf, -np.log(0.3), -np.log(0.02)],
    ])

    np.testing.assert_allclose(nll_pairs, expected_nll)
    np.testing.assert_allclose(nll_misses, [3.0, 3.0])
    np.testing.assert_allclose(nll_unassigned, [2.0, 2.0, 2.0])

    print("Negative-log-likelihood policy check passed.")

    print("Pair costs:")
    print(pair_costs)

    print("Missed-track costs:")
    print(miss_costs)

    print("Unassigned-detection costs:")
    print(unassigned_costs)

    expected_pairs = np.array([
        [-np.log(0.9 * 0.2), np.inf, -np.log(0.9 * 0.01)],
        [np.inf, -np.log(0.8 * 0.3), -np.log(0.8 * 0.02)],
    ])

    np.testing.assert_allclose(pair_costs, expected_pairs)
    np.testing.assert_allclose(miss_costs, -np.log([0.1, 0.2]))
    np.testing.assert_allclose(
        unassigned_costs,
        -np.log([0.01, 0.02, 0.01]),
    )

    print("Cost-matrix check passed.")
    augmented = build_augmented_cost_matrix(
        pair_costs,
        miss_costs,
        unassigned_costs,
    )

    expected_augmented = np.array([
        [pair_costs[0, 0], np.inf, pair_costs[0, 2],
         miss_costs[0], np.inf],

        [np.inf, pair_costs[1, 1], pair_costs[1, 2],
         np.inf, miss_costs[1]],

        [unassigned_costs[0], np.inf, np.inf, 0.0, 0.0],

        [np.inf, unassigned_costs[1], np.inf, 0.0, 0.0],

        [np.inf, np.inf, unassigned_costs[2], 0.0, 0.0],
    ])

    np.testing.assert_allclose(
        augmented,
        expected_augmented,
    )

    print("Augmented cost matrix:")
    print(augmented)
    print("Augmented-matrix check passed.")