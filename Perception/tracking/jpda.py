"""Exact event enumeration for small, fixed-existing-target JPDA problems.

Full-region model: null factor 1-PD; individual gates prune association edges.
Shared scalar PD and uniform positive clutter intensity. Inputs must already be
predicted to one timestamp and use the same observation space/frame/sensor.
Separate track marginals discard cross-track dependence; Gaussian reduction
can cause coalescence. IMM reduction preserves native modes and wrapped angles.
"""
from copy import deepcopy
from dataclasses import replace
from numbers import Integral

import numpy as np
from scipy.special import logsumexp


def _real(values, name):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    return np.asarray(values, dtype=float)


def _probabilities(values, name):
    """Validate probabilities, allowing only small floating-point drift."""
    values = _real(values, name)
    tolerance = 1e-10
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a nonempty probability vector")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite probabilities")
    total = float(values.sum())
    if (np.any(values < -tolerance)
            or np.any(values > 1.0 + tolerance)
            or not np.isclose(total, 1.0, rtol=0, atol=tolerance)):
        raise ValueError(
            f"{name} is invalid: min={values.min():.17g}, "
            f"max={values.max():.17g}, sum={total:.17g}"
        )
    # Event marginalization can yield 1 + a few machine epsilons.
    # Correct only after validating the original bounds and total.
    result = np.clip(values, 0.0, 1.0)
    return result / result.sum()


def _logs(values, name):
    values = _real(values, name)
    if np.any(np.isnan(values)) or np.any(np.isposinf(values)):
        raise ValueError(f"{name} must contain finite values or -inf")
    return values


def _dimension(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _validation(values, shape=None):
    values = np.asarray(values)
    if values.ndim != 2 or values.dtype != np.dtype(bool):
        raise ValueError("validation_matrix must be a two-dimensional Boolean array")
    if shape is not None and values.shape != shape:
        raise ValueError(f"validation_matrix must have shape {shape}")
    return values


def _events(events, n, m):
    result = []
    seen = set()
    for raw in events:
        event = tuple(raw)
        if len(event) != n:
            raise ValueError("Each event must contain one assignment per track")
        for assignment in event:
            if (isinstance(assignment, (bool, np.bool_))
                    or not isinstance(assignment, Integral)
                    or not 0 <= assignment <= m):
                raise ValueError("Event assignments must be integers in [0, M]")
        positive = [j for j in event if j > 0]
        if len(set(positive)) != len(positive):
            raise ValueError("An event cannot assign one detection twice")
        if event in seen:
            raise ValueError("Duplicate joint event")
        seen.add(event)
        result.append(event)
    if not result:
        raise ValueError("Provide at least one feasible event")
    return result


def enumerate_joint_events(validation_matrix):
    """Return unique feasible tuples; zero=null, j>0=measurement j-1."""
    gate = _validation(validation_matrix)
    n, _ = gate.shape
    choices = [np.flatnonzero(row) + 1 for row in gate]
    events, current, used = [], [], set()

    def explore(i):
        if i == n:
            events.append(tuple(current))
            return
        current.append(0)
        explore(i + 1)
        current.pop()
        for j in choices[i]:
            j = int(j)
            if j in used:
                continue
            current.append(j)
            used.add(j)
            explore(i + 1)
            used.remove(j)
            current.pop()

    explore(0)
    return events


def joint_event_log_weights(events, log_pair_factors, log_null_factors):
    pairs = _logs(log_pair_factors, "log_pair_factors")
    null = _logs(log_null_factors, "log_null_factors")
    if pairs.ndim != 2 or null.shape != (pairs.shape[0],):
        raise ValueError("Expected pair shape (N,M) and null shape (N,)")
    events = _events(events, *pairs.shape)
    return np.array([
        sum(null[i] if j == 0 else pairs[i, j - 1]
            for i, j in enumerate(event))
        for event in events
    ], dtype=float)


def normalize_joint_event_weights(log_weights):
    weights = _logs(log_weights, "log_weights")
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("log_weights must be a nonempty vector")
    normalizer = logsumexp(weights)
    if not np.isfinite(normalizer):
        raise ValueError("All joint events have zero weight")
    return np.exp(weights - normalizer)


def association_marginals(events, event_probabilities, *, number_of_tracks,
                          number_of_measurements):
    n = _dimension(number_of_tracks, "number_of_tracks")
    m = _dimension(number_of_measurements, "number_of_measurements")
    events = _events(events, n, m)
    probabilities = _probabilities(event_probabilities, "event_probabilities")
    if probabilities.size != len(events):
        raise ValueError("Event and probability counts differ")
    beta = np.zeros((n, m + 1))
    for event, probability in zip(events, probabilities):
        for i, j in enumerate(event):
            beta[i, j] += probability
    return beta


def _positive_scalar(value, name, probability=False):
    raw = _real(value, name)
    if raw.ndim != 0 or not np.isfinite(raw):
        raise ValueError(f"{name} must be a finite scalar")
    value = float(raw)
    if value <= 0 or (probability and value >= 1):
        raise ValueError(f"Invalid {name}")
    return value


def build_association_log_factors(predicted_filters, measurements,
                                  validation_matrix, *, detection_probability,
                                  clutter_intensity):
    """Read mixture likelihoods for IMMs; ordinary likelihoods otherwise."""
    filters, measurements = tuple(predicted_filters), tuple(measurements)
    gate = _validation(validation_matrix, (len(filters), len(measurements)))
    pd = _positive_scalar(detection_probability, "detection_probability", True)
    kappa = _positive_scalar(clutter_intensity, "clutter_intensity")
    pairs = np.full(gate.shape, -np.inf)
    for i, tracker in enumerate(filters):
        for j in np.flatnonzero(gate[i]):
            measurement = measurements[j]
            ll = _logs(tracker.innovation_diagnostics(
                measurement.value, R=measurement.covariance
            ).log_likelihood, "log_likelihood")
            if ll.ndim != 0:
                raise ValueError("log_likelihood must be scalar")
            pairs[i, j] = np.log(pd) + float(ll) - np.log(kappa)
    return pairs, np.full(len(filters), np.log1p(-pd))


def jpda_probabilities(predicted_filters, measurements, validation_matrix, *,
                       detection_probability, clutter_intensity):
    filters, measurements = tuple(predicted_filters), tuple(measurements)
    gate = _validation(validation_matrix, (len(filters), len(measurements)))
    pair, null = build_association_log_factors(
        filters, measurements, gate,
        detection_probability=detection_probability,
        clutter_intensity=clutter_intensity)
    events = enumerate_joint_events(gate)
    probabilities = normalize_joint_event_weights(
        joint_event_log_weights(events, pair, null))
    beta = association_marginals(
        events, probabilities, number_of_tracks=len(filters),
        number_of_measurements=len(measurements))
    return beta, events, probabilities


def combine_native_components(probabilities, means, covariances,
                              angle_indices=()):
    """Moment reduction with circular means and wrapped angular residuals.

    Angular Gaussian reduction is a local approximation. Rejects an ambiguous
    circular mean instead of choosing an arbitrary heading.
    """
    weights = _probabilities(probabilities, "component probabilities")
    means = _real(means, "means")
    covariances = _real(covariances, "covariances")
    if means.ndim != 2 or means.shape[0] != weights.size or means.shape[1] == 0:
        raise ValueError("means must have shape (components, positive dimension)")
    d = means.shape[1]
    if covariances.shape != (weights.size, d, d):
        raise ValueError("covariances have incompatible shape")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariances)):
        raise ValueError("Component states must be finite")
    angles = tuple(angle_indices)
    if len(set(angles)) != len(angles):
        raise ValueError("Duplicate angle index")
    for index in angles:
        if (isinstance(index, (bool, np.bool_))
                or not isinstance(index, Integral) or not 0 <= index < d):
            raise ValueError("Invalid angle index")
    for covariance in covariances:
        if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-10):
            raise ValueError("Component covariance must be symmetric")
        if np.linalg.eigvalsh(covariance).min() < -1e-10:
            raise ValueError("Component covariance must be positive semidefinite")
    active = weights > 0
    weights, means, covariances = weights[active], means[active], covariances[active]
    if weights.size == 1:
        return means[0].copy(), covariances[0].copy()
    mean = weights @ means
    for index in angles:
        sine = weights @ np.sin(means[:, index])
        cosine = weights @ np.cos(means[:, index])
        if np.hypot(sine, cosine) <= 1e-12:
            raise ValueError("Ambiguous angular mixture: one Gaussian is unsuitable")
        mean[index] = np.arctan2(sine, cosine)
    delta = means - mean
    for index in angles:
        delta[:, index] = (delta[:, index] + np.pi) % (2 * np.pi) - np.pi
    covariance = np.sum(weights[:, None, None] * (
        covariances + delta[:, :, None] * delta[:, None, :]), axis=0)
    return mean, 0.5 * (covariance + covariance.T)


def _conditional_posterior(tracker, measurements, probabilities):
    """Only construct components with nonzero posterior probability."""
    weights = _probabilities(probabilities, "association probabilities")
    if weights.size != len(measurements) + 1:
        raise ValueError("Association vector must have M+1 entries")
    prior = tracker.state_snapshot()
    means, covariances, retained = [], [], []
    for j in np.flatnonzero(weights > 0):
        if j == 0:
            state = prior
        else:
            candidate = deepcopy(tracker)
            measurement = measurements[j - 1]
            candidate.update(measurement.value, R=measurement.covariance)
            state = candidate.state_snapshot()
        means.append(state.x.copy())
        covariances.append(state.P.copy())
        retained.append(weights[j])
    return combine_native_components(
        retained, means, covariances,
        getattr(tracker, "state_angle_indices", ()))


def _distinct_filters(filters, imm=False):
    underlying = ([a.filter for bank in filters for a in bank.filters]
                  if imm else list(filters))
    if len({id(f) for f in underlying}) != len(underlying):
        raise ValueError("Tracks and modes must not share underlying filters")


def jpda_update(predicted_filters, measurements, validation_matrix, *,
                detection_probability, clutter_intensity):
    """Update individual Gaussian filters; use imm_jpda_update for IMM banks.

    All posteriors are prepared first. A replace_state failure during commit
    may still leave ordinary filters partly updated; no rollback is promised.
    """
    filters, measurements = tuple(predicted_filters), tuple(measurements)
    if any(hasattr(f, "mode_probabilities") for f in filters):
        raise TypeError("Use imm_jpda_update for IMM banks")
    _distinct_filters(filters)
    beta, events, probabilities = jpda_probabilities(
        filters, measurements, validation_matrix,
        detection_probability=detection_probability,
        clutter_intensity=clutter_intensity)
    states = [_conditional_posterior(f, measurements, beta[i])
              for i, f in enumerate(filters)]
    for tracker, (mean, covariance) in zip(filters, states):
        tracker.replace_state(mean, covariance)
    return beta, events, probabilities


def imm_mode_association_probabilities(predicted_imm, measurements,
                                       association_probabilities):
    """rho[r,j] = P(mode r, association j | all observations).

    Assumes the supplied beta uses this IMM's exact mixture likelihood and
    mode-independent PD/null factors. Does not mutate the bank.
    """
    measurements = tuple(measurements)
    # Also checks bank health using its public checkpoint contract.
    checkpoint = predicted_imm.checkpoint()
    prior = _probabilities(checkpoint.probabilities, "predicted mode probabilities")
    beta = _probabilities(association_probabilities, "association probabilities")
    if beta.size != len(measurements) + 1:
        raise ValueError("Association vector must have M+1 entries")
    rho = np.zeros((prior.size, beta.size))
    rho[:, 0] = prior * beta[0]
    for j, measurement in enumerate(measurements, start=1):
        if beta[j] == 0:
            continue
        ll = predicted_imm.measurement_log_likelihoods(
            measurement.value, R=measurement.covariance)
        conditional = predicted_imm.posterior_mode_probabilities(ll)
        rho[:, j] = beta[j] * conditional
    return rho, rho.sum(axis=1)


def imm_jpda_update(predicted_imms, measurements, validation_matrix, *,
                    detection_probability, clutter_intensity):
    """Update heterogeneous IMM banks in native mode coordinates.

    Same three return values as jpda_update. No prediction or transition is
    applied here. Uses the supplied IMM's checkpoint validation/commit contract.
    Preparation failures leave banks unchanged. Commit failures trigger restore
    attempts for all banks; failed recovery is explicitly reported.
    """
    banks, measurements = tuple(predicted_imms), tuple(measurements)
    if len({id(bank) for bank in banks}) != len(banks):
        raise ValueError("Each track needs its own IMM bank")
    _distinct_filters(banks, imm=True)
    originals = [bank.checkpoint() for bank in banks]
    beta, events, probabilities = jpda_probabilities(
        banks, measurements, validation_matrix,
        detection_probability=detection_probability,
        clutter_intensity=clutter_intensity)
    proposed = []
    for i, bank in enumerate(banks):
        rho, posterior_modes = imm_mode_association_probabilities(
            bank, measurements, beta[i])
        states = []
        for r, adapter in enumerate(bank.filters):
            if posterior_modes[r] == 0:
                # Its conditional state is undefined: retain a valid dormant
                # prediction. A future IMM transition may reactivate this mode.
                states.append(originals[i].states[r])
                continue
            conditional_beta = rho[r] / posterior_modes[r]
            mean, covariance = _conditional_posterior(
                adapter, measurements, conditional_beta)
            states.append(replace(originals[i].states[r], x=mean, P=covariance))
        proposed.append(replace(originals[i], states=tuple(states),
                                probabilities=posterior_modes))
    try:
        for bank, checkpoint in zip(banks, proposed):
            bank.restore_checkpoint(checkpoint)
    except Exception as commit_error:
        recovery_errors = []
        for i, (bank, checkpoint) in enumerate(zip(banks, originals)):
            try:
                bank.restore_checkpoint(checkpoint)
            except Exception as error:
                recovery_errors.append((i, str(error)))
        if recovery_errors:
            raise RuntimeError(
                f"IMM-JPDA commit failed and recovery failed: {recovery_errors}"
            ) from commit_error
        raise
    return beta, events, probabilities


def _self_check():
    gate = np.ones((2, 2), dtype=bool)
    events = enumerate_joint_events(gate)
    expected = np.array([.04, .6, .4, .8, 8., .2, 3.])
    logs = joint_event_log_weights(events, np.log([[4., 1.], [3., 2.]]),
                                   np.log([.2, .2]))
    np.testing.assert_allclose(np.exp(logs), expected)
    p = normalize_joint_event_weights(logs)
    beta = association_marginals(events, p, number_of_tracks=2,
                                 number_of_measurements=2)
    np.testing.assert_allclose(beta, np.array([[1.04, 8.8, 3.2],
                                              [1.04, 3.6, 8.4]]) / 13.04)
    assert enumerate_joint_events(np.zeros((0, 3), bool)) == [()]
    assert enumerate_joint_events(np.zeros((2, 0), bool)) == [(0, 0)]
    mean, covariance = combine_native_components(
        [.5, .5], [[np.pi - .01], [-np.pi + .01]], [[[.1]], [[.1]]], (0,))
    np.testing.assert_allclose(abs(mean[0]), np.pi)
    np.testing.assert_allclose(covariance, [[.1001]])
    print("Joint-event, marginal, empty-input and angular checks passed.")
    print("Association marginals:\n", beta)


if __name__ == "__main__":
    _self_check()
