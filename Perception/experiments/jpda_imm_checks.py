"""Controlled IMM-JPDA checks using the existing CV/CA/CTRV/CTRA setup.

Run: python3 -m Perception.experiments.jpda_imm_check
Certain-association tests inject a deterministic association posterior to test
limiting-case algebra, not to claim finite-clutter likelihoods imply certainty.
"""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Perception.experiments.imm_setup import build_imm
from Perception.tracking.gating import Gating
from Perception.tracking.jpda import (
    imm_jpda_update,
    imm_mode_association_probabilities,
    jpda_probabilities,
)

PD = 0.9
KAPPA = 0.01
R = np.diag([0.7**2, 0.7**2])


def snapshots(bank):
    return [adapter.state_snapshot() for adapter in bank.filters]


def assert_covariance(covariance):
    assert np.all(np.isfinite(covariance))
    np.testing.assert_allclose(covariance, covariance.T, rtol=0, atol=1e-10)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-9


def assert_state_equal(actual, expected, angles=(), *, exact=False):
    if exact:
        np.testing.assert_array_equal(actual.x, expected.x)
        np.testing.assert_array_equal(actual.P, expected.P)
        return
    delta = actual.x - expected.x
    for index in angles:
        delta[index] = (delta[index] + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(delta, np.zeros_like(delta), rtol=0, atol=1e-9)
    np.testing.assert_allclose(actual.P, expected.P, rtol=1e-9, atol=1e-10)


def assert_bank_unchanged(bank, prior_states, prior_probabilities):
    np.testing.assert_array_equal(bank.mode_probabilities, prior_probabilities)
    for actual, expected in zip(snapshots(bank), prior_states):
        assert_state_equal(actual, expected, exact=True)
    assert not bank.failed


def reference_mixture(weights, states, angle_indices):
    """Independent moment calculation in one mode's native coordinates."""
    active = np.flatnonzero(weights > 0)
    if active.size == 1:
        state = states[active[0]]
        return state.x.copy(), state.P.copy()
    mean = sum(weights[j] * states[j].x for j in active)
    for index in angle_indices:
        sine = sum(weights[j] * np.sin(states[j].x[index]) for j in active)
        cosine = sum(weights[j] * np.cos(states[j].x[index]) for j in active)
        if np.hypot(sine, cosine) <= 1e-12:
            raise ValueError("Reference angular mixture is ambiguous")
        mean[index] = np.arctan2(sine, cosine)
    covariance = np.zeros_like(states[0].P)
    for j in active:
        delta = states[j].x - mean
        for index in angle_indices:
            delta[index] = (delta[index] + np.pi) % (2 * np.pi) - np.pi
        covariance += weights[j] * (states[j].P + np.outer(delta, delta))
    return mean, covariance


def update(banks, measurements, validation):
    return imm_jpda_update(
        banks, measurements, validation,
        detection_probability=PD, clutter_intensity=KAPPA,
    )


def main():
    predicted = build_imm()
    assert len(predicted.filters) == 4, "Expected CV/CA/CTRV/CTRA bank"
    predicted.predict(dt=0.2)
    priors = snapshots(predicted)
    prior_modes = predicted.mode_probabilities.copy()
    print("Native mode dimensions:", [state.x.size for state in priors])
    print("Native angle indices:", [a.state_angle_indices for a in predicted.filters])

    prediction = predicted.measurement_prediction(R=R)
    assert prediction.mean.shape == (2,), "Expected Cartesian position observations"
    measurements = [
        SimpleNamespace(value=prediction.mean + offset, covariance=R.copy())
        for offset in (np.array([0.4, 0.1]), np.array([-0.5, -0.2]))
    ]
    gate = Gating(gate_probability=0.99, measurement_dim=2)
    _, validation = gate.validate([predicted], measurements)
    assert np.all(validation), "Controlled candidates should pass gating"

    beta, events, probabilities = jpda_probabilities(
        [predicted], measurements, validation,
        detection_probability=PD, clutter_intensity=KAPPA,
    )
    rho, expected_modes = imm_mode_association_probabilities(
        predicted, measurements, beta[0])
    np.testing.assert_allclose(rho.sum(axis=0), beta[0])
    np.testing.assert_allclose(rho.sum(axis=1), expected_modes)
    np.testing.assert_allclose(expected_modes.sum(), 1.0)
    assert np.all(rho >= 0)
    assert_bank_unchanged(predicted, priors, prior_modes)
    print("Mode-association marginals agree; prediction unchanged.")

    # Build independent full-IMM branches: null plus one ordinary update per z.
    branches = [deepcopy(predicted)]
    for measurement in measurements:
        branch = deepcopy(predicted)
        branch.update(measurement.value, R=measurement.covariance)
        branches.append(branch)
    branch_modes = np.column_stack([b.mode_probabilities for b in branches])
    reference_rho = branch_modes * beta[0][None, :]
    np.testing.assert_allclose(rho, reference_rho)
    reference_modes = reference_rho.sum(axis=1)

    posterior = deepcopy(predicted)
    actual_beta, actual_events, actual_probabilities = update(
        [posterior], measurements, validation)
    np.testing.assert_allclose(actual_beta, beta)
    assert actual_events == events
    np.testing.assert_allclose(actual_probabilities, probabilities)
    np.testing.assert_allclose(posterior.mode_probabilities, reference_modes)

    for r, adapter in enumerate(posterior.filters):
        actual = adapter.state_snapshot()
        if reference_modes[r] == 0:
            assert_state_equal(actual, priors[r], exact=True)
        else:
            weights = reference_rho[r] / reference_modes[r]
            states = [branch.filters[r].state_snapshot() for branch in branches]
            mean, covariance = reference_mixture(weights, states, adapter.state_angle_indices)
            expected = SimpleNamespace(x=mean, P=covariance)
            assert_state_equal(actual, expected, adapter.state_angle_indices)
        assert_covariance(actual.P)
    assert_covariance(posterior.state_snapshot().P)
    print("Mixed-association mode probabilities and native posteriors match IMM branches.")

    # Inject certainty to test equivalence with a normal IMM measurement update.
    certain = deepcopy(predicted)
    deterministic = (np.array([[0., 1.]]), [(1,)], np.array([1.]))
    with patch("Perception.tracking.jpda.jpda_probabilities", return_value=deterministic):
        update([certain], measurements[:1], np.ones((1, 1), dtype=bool))
    np.testing.assert_allclose(certain.mode_probabilities, branches[1].mode_probabilities)
    for actual, expected, adapter in zip(
        snapshots(certain), snapshots(branches[1]), certain.filters
    ):
        assert_state_equal(actual, expected, adapter.state_angle_indices)
    print("Certain association reproduces an ordinary IMM update.")

    for label, observations, allowed in (
        ("Empty scan", [], np.zeros((1, 0), dtype=bool)),
        ("All-forbidden gate", measurements, np.zeros((1, 2), dtype=bool)),
    ):
        bank = deepcopy(predicted)
        null_beta, null_events, _ = update([bank], observations, allowed)
        np.testing.assert_allclose(null_beta[0, 0], 1.)
        np.testing.assert_allclose(null_beta[0, 1:], 0.)
        assert null_events == [(0,)]
        assert_bank_unchanged(bank, priors, prior_modes)
        print(f"{label} preserves all mode predictions and probabilities.")

    # Zero-probability modes must remain valid, without division by zero.
    dormant = deepcopy(predicted)
    dormant.mode_probabilities = np.array([1., 0., 0., 0.])
    dormant_priors = snapshots(dormant)
    update([dormant], measurements, validation)
    np.testing.assert_array_equal(dormant.mode_probabilities[1:], [0., 0., 0.])
    for actual, expected in zip(snapshots(dormant)[1:], dormant_priors[1:]):
        assert_state_equal(actual, expected, exact=True)
    print("Zero-probability modes handled without invalid conditional weights.")

    # Two distinct banks exercise cross-track measurement competition.
    banks = [deepcopy(predicted), deepcopy(predicted)]
    for adapter in banks[1].filters:
        state = adapter.state_snapshot()
        shifted = state.x.copy()
        shifted[0] += 0.6
        adapter.replace_state(shifted, state.P)
    _, joint_gate = gate.validate(banks, measurements)
    reverse = deepcopy(banks[::-1])
    joint_beta, _, _ = update(banks, measurements, joint_gate)
    reversed_beta, _, _ = update(reverse, measurements, joint_gate[::-1])
    np.testing.assert_allclose(joint_beta.sum(axis=1), np.ones(2))
    assert np.all(joint_beta[:, 1:].sum(axis=0) <= 1. + 1e-12)
    np.testing.assert_allclose(reversed_beta, joint_beta[::-1])
    for actual_bank, expected_bank in zip(reverse, banks[::-1]):
        np.testing.assert_allclose(actual_bank.mode_probabilities, expected_bank.mode_probabilities)
        for actual, expected, adapter in zip(
            snapshots(actual_bank), snapshots(expected_bank), actual_bank.filters
        ):
            assert_state_equal(actual, expected, adapter.state_angle_indices)
    print("Two-bank exclusivity and track-order checks passed.")

    # Ensure the complete bank remains usable by the next IMM cycle.
    posterior.predict(dt=0.2)
    np.testing.assert_allclose(posterior.mode_probabilities.sum(), 1.)
    for state in snapshots(posterior):
        assert_covariance(state.P)
    assert_covariance(posterior.state_snapshot().P)
    assert not posterior.failed
    assert_bank_unchanged(predicted, priors, prior_modes)
    print("Updated heterogeneous bank completes the next prediction.")
    print("\nAssociation probabilities:", beta[0])
    print("Posterior mode probabilities:", expected_modes)
    print("\nAll heterogeneous IMM-JPDA integration checks passed.")


if __name__ == "__main__":
    main()
