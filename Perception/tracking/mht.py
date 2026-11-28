
from copy import deepcopy
import numpy as np
from itertools import product
from scipy.special import logsumexp
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class AssociationHypothesis:
    history: tuple
    log_weight: float
    tracks: tuple = ()

def normalize_log_scores(log_scores):
    log_scores = np.asarray(log_scores, dtype=float)

    normalizer = logsumexp(log_scores)

    if not np.isfinite(normalizer):
        raise ValueError("No finite event evidence")

    return np.exp(log_scores - normalizer)

def extend_parent(
    parent,
    log_pair_factors,
    log_null_factors,
    clutter_baseline=0.0,
    validation_matrix=None,
    measurements=None,

):
    number_of_tracks, number_of_measurements = log_pair_factors.shape

    if parent.tracks and len(parent.tracks) != number_of_tracks:
        raise ValueError(
            "Parent track count must match the factor matrix rows"
        )

    if measurements is not None:
        if len(measurements) != number_of_measurements:
            raise ValueError("Measurement count must match factor columns")

        if len(parent.tracks) != number_of_tracks:
            raise ValueError("Measurement updates require all track estimators")

    events = enumerate_events(
        number_of_tracks,
        number_of_measurements,
        validation_matrix=validation_matrix,
    )

    children = []

    for event in events:
        extension_score = event_log_score(
            event, log_pair_factors, log_null_factors
        )
        if measurements is None:
            child_tracks = clone_tracks(parent.tracks)
        else:
            child_tracks = update_assigned_tracks(
                parent.tracks, event, measurements
            )

        extension_log_evidence = extension_score + clutter_baseline

        child = AssociationHypothesis(
            history=parent.history + (event,),
            log_weight=float(
                child_log_weights(
                    parent.log_weight,
                    extension_log_evidence,
                )
            ),
            tracks=child_tracks,
        )
        children.append(child)

    return children


def build_log_factors(
    log_likelihoods,
    detection_probability,
    clutter_intensity,
):
    if not 0.0 < detection_probability < 1.0:
        raise ValueError("Detection probability must be between 0 and 1")

    if not np.isfinite(clutter_intensity) or clutter_intensity <= 0:
        raise ValueError("Clutter intensity must be finite and positive")

    log_likelihoods = np.asarray(log_likelihoods, dtype=float)

    if log_likelihoods.ndim != 2:
        raise ValueError("Log likelihoods must have shape (tracks, detections)")

    log_pair_factors = (
        np.log(detection_probability)
        + log_likelihoods
        - np.log(clutter_intensity)
    )

    log_null_factors = np.full(
        log_likelihoods.shape[0],
        np.log1p(-detection_probability),
    )

    return log_pair_factors, log_null_factors

def retain_best_hypotheses(hypotheses, max_hypotheses):
    if type(max_hypotheses) is not int or max_hypotheses < 1:
        raise ValueError("max_hypotheses must be a positive integer")

    hypotheses = list(hypotheses)

    if not hypotheses:
        raise ValueError("No hypotheses to retain")

    log_weights = np.array(
        [h.log_weight for h in hypotheses],
        dtype=float,
    )

    if np.any(np.isnan(log_weights) | np.isposinf(log_weights)):
        raise ValueError("Invalid hypothesis log weights")

    finite = [
        h for h in hypotheses
        if np.isfinite(h.log_weight)
    ]

    if not finite:
        raise ValueError("No finite-weight hypotheses")

    ranked = sorted(
        finite,
        key=lambda h: h.log_weight,
        reverse=True,
    )

    return normalize_hypotheses(ranked[:max_hypotheses])


def event_passes_gates(event, validation_matrix):
    number_of_tracks, number_of_measurements = validation_matrix.shape

    if not is_valid_event(
        event, number_of_tracks, number_of_measurements
    ):
        return False

    for i, assignment in enumerate(event):
        if assignment == 0:
            continue

        if not validation_matrix[i, assignment - 1]:
            return False

    return True

def normalize_hypotheses(hypotheses):
    log_weights = [h.log_weight for h in hypotheses]
    normalizer = logsumexp(log_weights)

    if not np.isfinite(normalizer):
        raise ValueError("No finite hypothesis evidence")

    return [
        replace(
            h,
            log_weight=float(h.log_weight - normalizer),
        )
        for h in hypotheses
    ]


def clutter_log_baseline(
    number_of_measurements,
    clutter_intensity,
    observation_volume,
):
    expected_clutter_count = (
        clutter_intensity * observation_volume
    )

    return (
        -expected_clutter_count
        + number_of_measurements * np.log(clutter_intensity)
    )

def has_unique_detections(event):
    assigned = [j for j in event if j > 0]
    return len(assigned) == len(set(assigned))


def is_valid_event(event, number_of_tracks, number_of_measurements):
    if len(event) != number_of_tracks:
        return False

    for j in event:
        if type(j) is not int:
            return False

        if j < 0 or j > number_of_measurements:
            return False

    return has_unique_detections(event)

def event_log_score(event, log_pair_factors, log_null_factors):
    number_of_tracks, number_of_measurements = log_pair_factors.shape

    if not is_valid_event(
        event, number_of_tracks, number_of_measurements
    ):
        raise ValueError("Invalid association event")

    if log_null_factors.shape != (number_of_tracks,):
        raise ValueError("Provide one null factor per track")

    score = 0.0

    for i, assignment in enumerate(event):
        if assignment == 0:
            score += log_null_factors[i]
        else:
            score += log_pair_factors[i, assignment - 1]

    return score


def mht_scan(
    parents,
    measurements,
    dt,
    gating,
    detection_probability,
    clutter_intensity,
    max_hypotheses,
):
    parents = tuple(parents)
    measurements = tuple(measurements)
    all_children = []

    for parent in parents:
        predicted = predict_parent(parent, dt)

        _, valid = gating.validate(
            predicted.tracks, measurements
        )

        log_likelihoods = measurement_log_likelihoods(
            predicted.tracks, measurements
        )

        pair, null = build_log_factors(
            log_likelihoods,
            detection_probability=detection_probability,
            clutter_intensity=clutter_intensity,
        )

        children = extend_parent(
            predicted,
            pair,
            null,
            validation_matrix=valid,
            measurements=measurements,
        )

        all_children.extend(children)

    return retain_best_hypotheses(
        all_children, max_hypotheses
    )


def rank_events(events, log_pair_factors, log_null_factors):
    scored_events = []

    for event in events:
        score = event_log_score(
            event, log_pair_factors, log_null_factors
        )
        scored_events.append((event, score))

    return sorted(
        scored_events,
        key=lambda item: item[1],
        reverse=True,
    )


def child_log_weights(parent_log_weight, extension_log_evidence):
    return parent_log_weight + np.asarray(
        extension_log_evidence, dtype=float
    )


def enumerate_events(
    number_of_tracks,
    number_of_measurements,
    validation_matrix=None,
):
    if validation_matrix is None:
        choices = [
            list(range(number_of_measurements + 1))
            for _ in range(number_of_tracks)
        ]
    else:
        validation_matrix = np.asarray(validation_matrix)

        expected_shape = (
            number_of_tracks,
            number_of_measurements,
        )

        if validation_matrix.shape != expected_shape:
            raise ValueError("Validation matrix shape mismatch")

        if validation_matrix.dtype != np.dtype(bool):
            raise ValueError("Validation matrix must be Boolean")

        choices = [
            [0] + [
                int(j) + 1
                for j in np.flatnonzero(validation_matrix[i])
            ]
            for i in range(number_of_tracks)
        ]

    return [
        event
        for event in product(*choices)
        if has_unique_detections(event)
    ]





def clone_tracks(tracks):
    return tuple(deepcopy(track) for track in tracks)

def predict_parent(parent, dt):
    if not np.isfinite(dt) or dt < 0:
        raise ValueError("dt must be finite and nonnegative")

    if not parent.tracks:
        raise ValueError("Prediction requires track estimators")

    predicted_tracks = clone_tracks(parent.tracks)

    for track in predicted_tracks:
        track.predict(dt)

    return replace(parent, tracks=predicted_tracks)

def update_assigned_tracks(predicted_tracks, event, measurements):
    if not is_valid_event(
        event, len(predicted_tracks), len(measurements)
    ):
        raise ValueError("Invalid association event")

    child_tracks = clone_tracks(predicted_tracks)

    for i, assignment in enumerate(event):
        if assignment == 0:
            continue

        measurement = measurements[assignment - 1]
        child_tracks[i].update_measurement(measurement)

    return child_tracks

def measurement_log_likelihoods(predicted_tracks, measurements):
    values = np.empty(
        (len(predicted_tracks), len(measurements)),
        dtype=float,
    )

    for i, track in enumerate(predicted_tracks):
        for j, measurement in enumerate(measurements):
            diagnostic = track.innovation_diagnostics(
                measurement.value,
                R=measurement.covariance,
            )

            log_likelihood = float(diagnostic.log_likelihood)

            if np.isnan(log_likelihood) or np.isposinf(log_likelihood):
                raise ValueError("Invalid measurement log likelihood")

            values[i, j] = log_likelihood

    return values


if __name__ == "__main__":
    root = AssociationHypothesis(
        history=(),
        log_weight=0.0,
    )

    log_likelihoods = np.log([
        [0.2, 0.01],
        [0.03, 0.3],
    ])

    pair, null = build_log_factors(
        log_likelihoods,
        detection_probability=0.9,
        clutter_intensity=0.02,
    )

    baseline = clutter_log_baseline(
        number_of_measurements=2,
        clutter_intensity=0.02,
        observation_volume=40.0,
    )

    validation_matrix = np.array([
        [True, False],
        [False, True],
    ])

    gated_children = extend_parent(
        root,
        pair,
        null,
        clutter_baseline=baseline,
        validation_matrix=validation_matrix,
    )

    print("Gated children:", len(gated_children))

    for child in gated_children:
        print(child.history[-1])

    original_tracks = (
        {"x": np.array([1.0, 2.0])},
    )

    branch_a = clone_tracks(original_tracks)
    branch_b = clone_tracks(original_tracks)

    branch_a[0]["x"][0] = 99.0

    print("Original:", original_tracks[0]["x"])
    print("Branch A:", branch_a[0]["x"])
    print("Branch B:", branch_b[0]["x"])

    hypothesis = AssociationHypothesis(
        history=(),
        log_weight=0.0,
        tracks=clone_tracks(original_tracks),
    )

    normalized = normalize_hypotheses([hypothesis])

    print("Stored state:", normalized[0].tracks[0]["x"])
    print("Weight:", np.exp(normalized[0].log_weight))

    parent_with_tracks = AssociationHypothesis(
        history=(),
        log_weight=0.0,
        tracks=clone_tracks((
            {"x": np.array([1.0, 2.0])},
            {"x": np.array([3.0, 4.0])},
        )),
    )

    children = extend_parent(
        parent_with_tracks,
        pair,
        null,
        clutter_baseline=baseline,
        validation_matrix=validation_matrix,
    )

    children[0].tracks[0]["x"][0] = 77.0

    print("Parent:", parent_with_tracks.tracks[0]["x"])
    print("Child 0:", children[0].tracks[0]["x"])
    print("Child 1:", children[1].tracks[0]["x"])

    mismatched_parent = AssociationHypothesis(
        history=(),
        log_weight=0.0,
        tracks=clone_tracks((
            {"x": np.array([1.0, 2.0])},
        )),
    )

    try:
        extend_parent(
            mismatched_parent,
            pair,
            null,
            clutter_baseline=baseline,
        )
    except ValueError as error:
        print(error)

    class ToyTrack:
        def __init__(self, position, velocity):
            self.x = np.array([position, velocity], dtype=float)

        def predict(self, dt):
            self.x[0] += self.x[1] * dt

        def update_measurement(self, measurement):
            self.x[0] = float(measurement)
    parent = AssociationHypothesis(
        history=(),
        log_weight=0.0,
        tracks=(ToyTrack(1.0, 2.0),),
    )


    predicted_parent = predict_parent(parent, dt=0.5)

    print("Parent:", parent.tracks[0].x)
    print("Predicted:", predicted_parent.tracks[0].x)

    assert predicted_parent.history == parent.history
    assert predicted_parent.log_weight == parent.log_weight


    predicted_tracks = (
        ToyTrack(2.0, 2.0),
        ToyTrack(8.0, -1.0),
    )

    child_tracks = update_assigned_tracks(
        predicted_tracks,
        event=(1, 0),
        measurements=[2.5],
    )

    print("Predicted A:", predicted_tracks[0].x)
    print("Child A:", child_tracks[0].x)
    print("Child B:", child_tracks[1].x)