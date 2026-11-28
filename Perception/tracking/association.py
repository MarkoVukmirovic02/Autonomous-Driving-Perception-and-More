from numbers import Integral
import numpy as np

from .association_costs import (
    build_association_cost_matrix,
    build_augmented_cost_matrix,
)
from .Hungarian import Hungarian



def decode_assignment(
    row_to_col,
    number_of_tracks,
    number_of_measurements,
):

    for name, value in (
        ("number_of_tracks", number_of_tracks),
        ("number_of_measurements", number_of_measurements),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be a nonnegative integer"
            )

    assignment = np.asarray(row_to_col)
    size = number_of_tracks + number_of_measurements

    if assignment.shape != (size,):
        raise ValueError(
            f"row_to_col must have shape ({size},)"
        )

    if size > 0 and assignment.dtype.kind not in "iu":
        raise ValueError(
            "row_to_col must contain integer indices"
        )

    if np.any(assignment < 0) or np.any(assignment >= size):
        raise ValueError(
            "Assignment column indices are out of range"
        )

    if np.unique(assignment).size != size:
        raise ValueError(
            "Each column must be assigned exactly once"
        )

    for j in range(number_of_measurements):
        column = int(assignment[number_of_tracks + j])

        if column < number_of_measurements and column != j:
            raise ValueError(
                f"Measurement dummy row {j} was assigned "
                "another measurement's column"
            )

    matches = []
    unmatched_tracks = []
    matched_measurements = set()

    for i in range(number_of_tracks):
        column = int(assignment[i])

        if column < number_of_measurements:
            matches.append((i, column))
            matched_measurements.add(column)
        else:
            if column != number_of_measurements + i:
                raise ValueError(
                    f"Track {i} was assigned another track's dummy column"
                )

            unmatched_tracks.append(i)

    unmatched_measurements = [
        j for j in range(number_of_measurements)
        if j not in matched_measurements
    ]


    return matches, unmatched_tracks, unmatched_measurements



def associate_gnn(
    tracks,
    measurements,
    gating,
    *,
    cost_policy,
    detection_probabilities=None,
    clutter_intensities=None,
    missed_track_costs=None,
    unassigned_detection_costs=None,
):
    """Associate already-predicted tracks with one sensor scan.

    Returned indices refer to the supplied tracks and measurements.
    Does not predict or update tracks.
    """
    number_of_tracks = len(tracks)
    number_of_measurements = len(measurements)

    distances, validation_matrix = gating.validate(
        tracks,
        measurements,
    )

    pair_costs, miss_costs, unassigned_costs = (
        build_association_cost_matrix(
            tracks,
            measurements,
            validation_matrix,
            cost_policy=cost_policy,
            detection_probabilities=detection_probabilities,
            clutter_intensities=clutter_intensities,
            missed_track_costs=missed_track_costs,
            unassigned_detection_costs=unassigned_detection_costs,
        )
    )
    if number_of_tracks == 0 or number_of_measurements == 0:
        return (
            [],
            list(range(number_of_tracks)),
            list(range(number_of_measurements)),
            float(np.sum(miss_costs) + np.sum(unassigned_costs)),
        )

    augmented_costs = build_augmented_cost_matrix(
        pair_costs,
        miss_costs,
        unassigned_costs,
    )

    solver=Hungarian(augmented_costs)


    row_to_col, col_to_row, total_cost, alpha, beta=solver.solve()


    matches, unmatched_tracks, unmatched_measurements = (
        decode_assignment(
            row_to_col,
            number_of_tracks,
            number_of_measurements,
        )
    )

    for i, j in matches:
        if not validation_matrix[i, j]:
            raise RuntimeError(
                f"Solver selected forbidden pair ({i}, {j})"
            )
    return (
        matches,
        unmatched_tracks,
        unmatched_measurements,
        total_cost,
    )


if __name__ == "__main__":
    from types import SimpleNamespace

    class ExampleTrack:
        def __init__(self, costs):
            self.costs = costs

        def innovation_diagnostics(self, z, R=None):
            j = int(z[0])
            return SimpleNamespace(
                log_likelihood=-self.costs[j],
            )

    class ExampleGating:
        def validate(self, tracks, measurements):
            shape = (len(tracks), len(measurements))
            return (
                np.zeros(shape),
                np.ones(shape, dtype=bool),
            )

    tracks = [
        ExampleTrack([1.0, 2.0]),
        ExampleTrack([1.5, 10.0]),
    ]

    measurements = [
        SimpleNamespace(
            value=np.array([j]),
            covariance=None,
        )
        for j in range(2)
    ]

    matches, unmatched_tracks, unmatched_measurements, cost = (
        associate_gnn(
            tracks,
            measurements,
            ExampleGating(),
            cost_policy="negative_log_likelihood",
            missed_track_costs=[20.0, 20.0],
            unassigned_detection_costs=[20.0, 20.0],
        )
    )

    assert matches == [(0, 1), (1, 0)]
    assert unmatched_tracks == []
    assert unmatched_measurements == []
    np.testing.assert_allclose(cost, 3.5)

    print("GNN matches:", matches)
    print("GNN total cost:", cost)
    print("GNN integration check passed.")


    matches, unmatched_tracks, unmatched_measurements, cost = (
        associate_gnn(
            tracks=[ExampleTrack([5.0])],
            measurements=measurements[:1],
            gating=ExampleGating(),
            cost_policy="negative_log_likelihood",
            missed_track_costs=[1.0],
            unassigned_detection_costs=[2.0],
        )
    )

    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_measurements == [0]
    np.testing.assert_allclose(cost, 3.0)

    print("GNN unmatched-alternative check passed.")

    class RestrictedGating:
        def validate(self, tracks, measurements):
            return (
                np.zeros((2, 2)),
                np.array([
                    [False, True],
                    [True, True],
                ]),
            )

    matches, unmatched_tracks, unmatched_measurements, cost = (
        associate_gnn(
            tracks=[
                ExampleTrack([0.0, 2.0]),
                ExampleTrack([1.5, 0.0]),
            ],
            measurements=measurements,
            gating=RestrictedGating(),
            cost_policy="negative_log_likelihood",
            missed_track_costs=[20.0, 20.0],
            unassigned_detection_costs=[20.0, 20.0],
        )
    )

    assert matches == [(0, 1), (1, 0)]
    assert unmatched_tracks == []
    assert unmatched_measurements == []
    np.testing.assert_allclose(cost, 3.5)

    print("GNN forbidden-pair check passed.")

    empty_cases = [
        # No tracks: both detections remain unassigned.
        ([], measurements, [], [2.0, 3.0],
         ([], [], [0, 1], 5.0)),

        # No measurements: both tracks remain unmatched.
        (tracks, [], [4.0, 5.0], [],
         ([], [0, 1], [], 9.0)),

        # Neither tracks nor measurements.
        ([], [], [], [],
         ([], [], [], 0.0)),
    ]

    for test_tracks, test_measurements, misses, unassigned, expected in empty_cases:
        result = associate_gnn(
            tracks=test_tracks,
            measurements=test_measurements,
            gating=ExampleGating(),
            cost_policy="negative_log_likelihood",
            missed_track_costs=misses,
            unassigned_detection_costs=unassigned,
        )

        assert result[:3] == expected[:3]
        np.testing.assert_allclose(result[3], expected[3])

    print("GNN empty-input checks passed.")