"""Compare hard association, PDA and gated oracle on identical CV scans."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

from Perception.experiments.pda_cv_check import build_cv_filter
from Perception.tracking.gating import Gating
from Perception.tracking.pda import pda_probabilities, pda_update


DT = 0.2
SCANS = 150
PD = 0.9
PG = 0.99
R = np.diag([0.7**2, 0.7**2])

KAPPA = 0.02
LOWER = np.array([-30.0, -40.0])
UPPER = np.array([270.0, 40.0])

OUTAGE_START = 12.0
OUTAGE_END = 14.0
POLICIES = ("hard", "pda", "oracle_gated")


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def make_data(seed):
    """Generate one shared scan sequence; labels are for evaluation/oracle."""
    rng = np.random.default_rng(seed)
    times = DT * np.arange(1, SCANS + 1)

    truth = np.zeros((SCANS, 4))
    truth[:, 0] = 8.0 * times
    truth[:, 2] = 8.0

    clutter_mean = KAPPA * np.prod(UPPER - LOWER)
    scans = []

    for time, state in zip(times, truth):
        count = rng.poisson(clutter_mean)
        values = list(rng.uniform(LOWER, UPPER, size=(count, 2)))
        labels = [False] * count

        visible = not OUTAGE_START <= time < OUTAGE_END
        if visible and rng.random() < PD:
            values.append(
                state[:2] + rng.multivariate_normal(np.zeros(2), R)
            )
            labels.append(True)

        order = rng.permutation(len(values))
        measurements = [
            SimpleNamespace(
                value=np.asarray(values[index]).copy(),
                covariance=R.copy(),
            )
            for index in order
        ]
        labels = np.asarray(labels, dtype=bool)[order]
        scans.append((measurements, labels))

    return times, truth, scans


def fingerprint(scans):
    digest = hashlib.sha256()

    for measurements, labels in scans:
        digest.update(
            np.asarray([len(measurements)], dtype="<i8").tobytes()
        )
        for measurement in measurements:
            digest.update(
                np.asarray(measurement.value, dtype="<f8").tobytes()
            )
            digest.update(
                np.asarray(measurement.covariance, dtype="<f8").tobytes()
            )
        digest.update(labels.tobytes())

    return digest.hexdigest()


def run_policy(policy, initial_filter, times, truth, scans):
    tracker = deepcopy(initial_filter)
    gating = Gating(gate_probability=PG, measurement_dim=2)

    estimates = []
    covariances = []
    candidate_counts = []
    genuine_present = []
    genuine_in_gate = []
    masses = []
    decisions = []

    stage_seconds = {
        "prediction": [],
        "gating": [],
        "association_update": [],
    }

    for measurements, labels in scans:
        start = perf_counter()
        tracker.predict(dt=DT)
        stage_seconds["prediction"].append(perf_counter() - start)

        start = perf_counter()
        _, validation = gating.validate_shared_covariance(
        [tracker],
        measurements,)
        indices = np.flatnonzero(validation[0])
        candidates = [measurements[index] for index in indices]
        candidate_labels = labels[indices]
        stage_seconds["gating"].append(perf_counter() - start)

        candidate_counts.append(len(candidates))
        genuine_present.append(bool(labels.any()))
        genuine_in_gate.append(bool(candidate_labels.any()))

        start = perf_counter()
        selected = None

        if policy == "pda":
            beta = pda_update(
                tracker,
                candidates,
                detection_probability=PD,
                gate_probability=PG,
                clutter_intensity=KAPPA,
            )

        elif policy == "hard":
            log_likelihoods = [
                tracker.innovation_diagnostics(
                    measurement.value,
                    R=measurement.covariance,
                ).log_likelihood
                for measurement in candidates
            ]
            beta = pda_probabilities(
                log_likelihoods,
                detection_probability=PD,
                gate_probability=PG,
                clutter_intensity=KAPPA,
            )
            event = int(np.argmax(beta))
            if event > 0:
                selected = event - 1

        elif policy == "oracle_gated":
            # Hidden labels are used only by this diagnostic policy.
            genuine = np.flatnonzero(candidate_labels)
            if genuine.size:
                selected = int(genuine[0])
            beta = None

        else:
            raise ValueError(f"Unknown policy: {policy}")

        if policy != "pda" and selected is not None:
            measurement = candidates[selected]
            tracker.update(
                measurement.value,
                R=measurement.covariance,
            )

        stage_seconds["association_update"].append(
            perf_counter() - start
        )

        # Evaluation only: labels do not influence hard/PDA decisions.
        if beta is not None:
            mass = [
                float(beta[0]),
                float(beta[1:][candidate_labels].sum()),
                float(beta[1:][~candidate_labels].sum()),
            ]
            np.testing.assert_allclose(
                sum(mass), 1.0, rtol=0, atol=1e-12
            )
            masses.append(mass)

        if policy == "pda":
            decisions.append(-1)  # Weighted update; no hard selection.
        elif selected is None:
            decisions.append(0)
        else:
            decisions.append(1 if candidate_labels[selected] else 2)

        state = tracker.state_snapshot()
        estimates.append(state.x.copy())
        covariances.append(state.P[:2, :2].copy())

    estimates = np.asarray(estimates)
    covariances = np.asarray(covariances)

    errors = estimates[:, :2] - truth[:, :2]
    error_norms = np.linalg.norm(errors, axis=1)
    nees = np.array([
        error @ np.linalg.solve(covariance, error)
        for error, covariance in zip(errors, covariances)
    ])

    result = {
        "estimates": estimates,
        "position_covariances": covariances,
        "error_norms": error_norms,
        "position_nees": nees,
        "largest_position_std": np.sqrt(
            np.linalg.eigvalsh(covariances)[:, -1]
        ),
        "candidate_counts": np.asarray(candidate_counts),
        "genuine_present": np.asarray(genuine_present),
        "genuine_in_gate": np.asarray(genuine_in_gate),
        # Columns: null, genuine, clutter. Empty for oracle.
        "association_masses": np.asarray(masses).reshape(-1, 3),
        # -1=PDA; 0=unmatched; 1=genuine; 2=clutter.
        "decisions": np.asarray(decisions),
    }

    for stage, values in stage_seconds.items():
        result[f"{stage}_seconds"] = np.asarray(values)

    return result


def summarize(seed, policy, result, times):
    error = result["error_norms"]
    generated = int(result["genuine_present"].sum())
    accepted = int(result["genuine_in_gate"].sum())

    timing = {
        stage: float(1000 * result[f"{stage}_seconds"].mean())
        for stage in (
            "prediction", "gating", "association_update"
        )
    }

    metrics = {
        "seed": seed,
        "policy": policy,
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "maximum_error_m": float(error.max()),
        "mean_position_nees": float(result["position_nees"].mean()),
        "coverage_95_percent": float(
            100 * np.mean(result["position_nees"] <= chi2.ppf(0.95, 2))
        ),
        "generated_target_detections": generated,
        "accepted_target_detections": accepted,
        "gate_acceptance_percent": (
            100.0 * accepted / generated if generated else None
        ),
        "mean_candidates": float(result["candidate_counts"].mean()),
        "maximum_candidates": int(result["candidate_counts"].max()),
        "mean_stage_time_ms": timing,
        "mean_total_stage_time_ms": float(sum(timing.values())),
    }

    if policy != "pda":
        decisions = result["decisions"]
        metrics.update({
            "correct_updates": int(np.sum(decisions == 1)),
            "clutter_updates": int(np.sum(decisions == 2)),
            "unmatched": int(np.sum(decisions == 0)),
        })
    else:
        outage = (
            (times >= OUTAGE_START) & (times < OUTAGE_END)
        )
        names = ("null", "genuine", "clutter")
        for column, name in enumerate(names):
            values = result["association_masses"][:, column]
            metrics[f"mean_{name}_probability"] = float(values.mean())
            metrics[f"outage_mean_{name}_probability"] = float(
                values[outage].mean()
            )

    return metrics


def save_plots(output, seed, times, truth, results):
    figure, axes = plt.subplots(3, 1, figsize=(12, 12))
    axes[0].plot(truth[:, 0], truth[:, 1], "k-", label="Truth")

    for policy, result in results.items():
        estimates = result["estimates"]
        axes[0].plot(
            estimates[:, 0], estimates[:, 1], label=policy
        )
        axes[1].plot(times, result["error_norms"], label=policy)
        axes[2].plot(
            times, result["largest_position_std"], label=policy
        )

    axes[0].set(
        title=f"Single CV target in clutter — seed {seed}",
        xlabel="World x [m]", ylabel="World y [m]",
    )
    axes[1].set(ylabel="Position error [m]")
    axes[2].set(
        xlabel="Time [s]",
        ylabel="Largest position standard deviation [m]",
    )

    for axis in axes[1:]:
        axis.axvspan(OUTAGE_START, OUTAGE_END, color="grey", alpha=0.2)

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()

    figure.tight_layout()
    figure.savefig(output / "tracking.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True
    )
    pda = results["pda"]

    for column, name in enumerate(("Null", "Genuine", "Clutter")):
        axes[0].plot(
            times, pda["association_masses"][:, column], label=name
        )

    for policy, result in results.items():
        axes[1].step(
            times, result["candidate_counts"],
            where="mid", label=policy,
        )

    axes[0].set(
        ylabel="PDA probability",
        ylim=(-0.02, 1.02),
        title="Origin labels used only to evaluate probability mass",
    )
    axes[1].set(xlabel="Time [s]", ylabel="Gated candidates")

    for axis in axes:
        axis.axvspan(OUTAGE_START, OUTAGE_END, color="grey", alpha=0.2)
        axis.grid(alpha=0.3)
        axis.legend()

    figure.tight_layout()
    figure.savefig(output / "association_probabilities.png", dpi=160)
    plt.close(figure)


def aggregate(records, seeds):
    report = {}

    for policy in POLICIES:
        rows = [row for row in records if row["policy"] == policy]
        rmse = np.array([row["rmse_m"] for row in rows])

        report[policy] = {
            "runs": len(rows),
            "mean_run_rmse_m": float(rmse.mean()),
            # Equal-length runs.
            "pooled_rmse_m": float(np.sqrt(np.mean(rmse**2))),
            "median_run_rmse_m": float(np.median(rmse)),
            "sample_sd_run_rmse_m": (
                float(rmse.std(ddof=1)) if len(rows) > 1 else None
            ),
            "worst_rmse_m": float(rmse.max()),
            "worst_seed": rows[int(rmse.argmax())]["seed"],
            "mean_position_nees": float(np.mean([
                row["mean_position_nees"] for row in rows
            ])),
            "mean_coverage_95_percent": float(np.mean([
                row["coverage_95_percent"] for row in rows
            ])),
        }

    lookup = {(row["seed"], row["policy"]): row for row in records}
    differences = np.array([
        lookup[(seed, "pda")]["rmse_m"]
        - lookup[(seed, "hard")]["rmse_m"]
        for seed in seeds
    ])

    report["paired_pda_minus_hard"] = {
        "interpretation": "Negative differences favor PDA",
        "mean_difference_m": float(differences.mean()),
        "median_difference_m": float(np.median(differences)),
        "pda_lower_rmse_runs": int(np.sum(differences < 0)),
        "hard_lower_rmse_runs": int(np.sum(differences > 0)),
        "equal_rmse_runs": int(np.sum(differences == 0)),
        "differences_by_seed_m": {
            str(seed): float(value)
            for seed, value in zip(seeds, differences)
        },
    }

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if args.runs <= 0 or args.start_seed < 0:
        parser.error("runs must be positive and start-seed nonnegative")

    seeds = list(range(args.start_seed, args.start_seed + args.runs))
    output = (
        Path(__file__).resolve().parent
        / "pda_cv_sequence_fast_gating_results"
        / f"comparison_{seeds[0]}_{seeds[-1]}"
    )
    output.mkdir(parents=True, exist_ok=True)

    write_json(output / "configuration.json", {
        "seeds": seeds,
        "dt": DT,
        "scans": SCANS,
        "PD": PD,
        "PG": PG,
        "R": R.tolist(),
        "clutter_intensity": KAPPA,
        "observation_lower": LOWER.tolist(),
        "observation_upper": UPPER.tolist(),
        "expected_clutter_per_scan": float(
            KAPPA * np.prod(UPPER - LOWER)
        ),
        "outage": [OUTAGE_START, OUTAGE_END],
        "scope": (
            "Fixed CV truth and initialization; variable sensor randomness. "
            "All policies receive identical scans within each seed. "
            "PD remains fixed during the hidden scripted outage."
        ),
        "timing_scope": (
            "Prediction, gating and association/update measured separately. "
            "Timing excludes data generation, evaluation and plotting; "
            "these are diagnostic timings, not a controlled benchmark."
        ),
    })

    records = []

    for run_index, seed in enumerate(seeds, 1):
        print(
            f"\n=== Run {run_index}/{len(seeds)}: seed {seed} ===",
            flush=True,
        )

        times, truth, scans = make_data(seed)
        scan_fingerprint = fingerprint(scans)

        initial_filter = build_cv_filter()
        initial_filter.replace_state(
            np.array([0.3, -0.2, 7.5, 0.2]),
            np.diag([1.0, 1.0, 1.0, 1.0]),
        )

        seed_output = output / f"seed_{seed}"
        seed_output.mkdir(parents=True, exist_ok=True)
        results = {}

        for policy in POLICIES:
            result = run_policy(
                policy, initial_filter, times, truth, scans
            )

            if fingerprint(scans) != scan_fingerprint:
                raise RuntimeError("A policy modified the shared scans")

            metrics = summarize(seed, policy, result, times)
            metrics["scan_fingerprint"] = scan_fingerprint

            results[policy] = result
            records.append(metrics)

            np.savez_compressed(
                seed_output / f"{policy}.npz",
                times=times,
                truth=truth,
                **result,
            )
            write_json(seed_output / f"{policy}_metrics.json", metrics)
            write_json(output / "runs.json", records)

            print(json.dumps(metrics, indent=2), flush=True)

        if not args.no_plots:
            save_plots(seed_output, seed, times, truth, results)

    report = aggregate(records, seeds)
    write_json(output / "aggregate.json", report)

    print("\n=== Across-seed comparison ===")
    print(json.dumps(report, indent=2))
    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()