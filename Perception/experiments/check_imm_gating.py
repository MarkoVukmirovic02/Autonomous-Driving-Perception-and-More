import numpy as np
from types import SimpleNamespace

from Perception.experiments.imm_setup import build_imm
from Perception.tracking.gating import Gating


def main():
    imm = build_imm()

    # 1. Predict the one object track to the observation time.
    imm.predict(dt=0.2)

    R = np.diag([0.7**2, 0.7**2])

    # 2. Inspect the individual modes' measurement predictions.
    predictions = [
        adapter.measurement_prediction(R=R)
        for adapter in imm.filters
    ]

    print("Predicted mode probabilities:")
    print(imm.mode_probabilities)

    for name, prediction in zip(
        ("CV", "CA", "CTRV", "CTRA"), predictions
    ):
        print(f"{name} predicted position:", prediction.mean)

    # 3. Obtain combined measurement moments from the IMM.
    combined = imm.measurement_prediction(R=R)

    print("\nCombined predicted measurement:")
    print(combined.mean)

    print("Combined innovation covariance:")
    print(combined.covariance)

    # 4. Independently reconstruct the mixture moments.
    weights = imm.mode_probabilities.copy()
    means = np.stack([p.mean for p in predictions])

    manual_mean = weights @ means

    within_covariance = np.zeros((2, 2))
    between_covariance = np.zeros((2, 2))

    for weight, prediction in zip(weights, predictions):
        difference = prediction.mean - manual_mean

        within_covariance += weight * prediction.covariance
        between_covariance += weight * np.outer(
            difference, difference
        )

    manual_covariance = within_covariance + between_covariance

    np.testing.assert_allclose(
        combined.mean, manual_mean, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        combined.covariance,
        manual_covariance,
        rtol=1e-10,
        atol=1e-10,
    )

    print("\nBetween-mode covariance contribution:")
    print(between_covariance)

    # 5. Construct measurements with known normalized distances.
    #
    # If S = L L.T and z = mean + L w:
    # innovation = L w, so distance_squared = w.T w.
    L = np.linalg.cholesky(combined.covariance)

    normalized_offsets = [
        np.array([0.0, 0.0]),  # squared distance = 0
        np.array([1.0, 0.0]),  # squared distance = 1
        np.array([2.0, 1.0]),  # squared distance = 5
        np.array([3.0, 0.0]),  # squared distance = 9
    ]

    measurements = [
        SimpleNamespace(
            value=combined.mean + L @ offset,
            covariance=R.copy(),
        )
        for offset in normalized_offsets
    ]

    # Save predicted beliefs to check that gating does not change them.
    states_before = [
        adapter.state_snapshot() for adapter in imm.filters
    ]
    probabilities_before = imm.mode_probabilities.copy()

    # 6. Pass the ENTIRE IMM as one track.
    gating = Gating(gate_threshold=5.991)

    distances, valid = gating.validate(
        tracks=[imm],
        measurements=measurements,
    )

    print("\nSquared distances:")
    print(distances)

    print("Validation matrix:")
    print(valid)

    # 7. Verify the expected mathematical result.
    np.testing.assert_allclose(
        distances,
        [[0.0, 1.0, 5.0, 9.0]],
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_array_equal(
        valid,
        [[True, True, True, False]],
    )

    # 8. Verify that candidate evaluation did not modify the beliefs.
    np.testing.assert_array_equal(
        imm.mode_probabilities, probabilities_before
    )

    for adapter, before in zip(imm.filters, states_before):
        after = adapter.state_snapshot()
        np.testing.assert_array_equal(after.x, before.x)
        np.testing.assert_array_equal(after.P, before.P)

    print("\nIMM gating checks passed.")


if __name__ == "__main__":
    main()