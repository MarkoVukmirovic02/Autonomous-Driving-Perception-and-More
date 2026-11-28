"""Paired CV tracking experiment with and without a forced outage."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from Perception.experiments import pda_cv_sequence as base


CONDITIONS = ("no_forced_outage", "forced_outage")


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def make_paired_data(seed):
    """Generate once, then suppress target detections for the outage case."""
    rng = np.random.default_rng(seed)
    times = base.DT * np.arange(1, base.SCANS + 1)

    truth = np.zeros((base.SCANS, 4))
    truth[:, 0] = 8.0 * times
    truth[:, 2] = 8.0

    clutter_mean = base.KAPPA * np.prod(base.UPPER - base.LOWER)
    complete_scans = []
    outage_scans = []

    for time, state in zip(times, truth):
        count = rng.poisson(clutter_mean)

        values = list(
            rng.uniform(base.LOWER, base.UPPER, size=(count, 2))
        )
        labels = [False] * count

        # These draws occur regardless of the outage condition.
        detected = rng.random() < base.PD
        target_noise = rng.multivariate_normal(np.zeros(2), base.R)

        if detected:
            values.append(state[:2] + target_noise)
            labels.append(True)

        order = rng.permutation(len(values))

        measurements = [
            SimpleNamespace(
                value=np.asarray(values[index]).copy(),
                covariance=base.R.copy(),
            )
            for index in order
        ]
        labels = np.asarray(labels, dtype=bool)[order]

        complete_scans.append((measurements, labels.copy()))

        in_outage = base.OUTAGE_START <= time < base.OUTAGE_END
        keep = ~labels if in_outage else np.ones(len(labels), dtype=bool)

        retained = [
            SimpleNamespace(
                value=measurement.value.copy(),
                covariance=measurement.covariance.copy(),
            )
            for measurement, retain in zip(measurements, keep)
            if retain
        ]

        outage_scans.append((retained, labels[keep].copy()))

    # Verify pairing: clutter is identical everywhere; outside the outage,
    # the entire measurement collection is identical.
    removed = 0

    for time, complete, outage in zip(
        times, complete_scans, outage_scans
    ):
        full_measurements, full_labels = complete
        outage_measurements, outage_labels = outage

        full_clutter = [
            measurement
            for measurement, label in zip(full_measurements, full_labels)
            if not label
        ]
        outage_clutter = [
            measurement
            for measurement, label in zip(outage_measurements, outage_labels)
            if not label
        ]

        assert len(full_clutter) == len(outage_clutter)

        for first, second in zip(full_clutter, outage_clutter):
            np.testing.assert_array_equal(first.value, second.value)
            np.testing.assert_array_equal(
                first.covariance, second.covariance
            )

        in_outage = base.OUTAGE_START <= time < base.OUTAGE_END

        if in_outage:
            assert not outage_labels.any()
            removed += int(full_labels.sum())
        else:
            assert (
                base.fingerprint([complete])
                == base.fingerprint([outage])
            )

    return times, truth, {
        "no_forced_outage": complete_scans,
        "forced_outage": outage_scans,
    }, removed


def interval_rmse(errors, mask):
    return (
        float(np.sqrt(np.mean(errors[mask] ** 2)))
        if np.any(mask)
        else None
    )


def save_comparison_plot(output, seed, times, results):
    figure, axes = plt.subplots(
        len(base.POLICIES),
        1,
        figsize=(12, 10),
        sharex=True,
    )

    for axis, policy in zip(axes, base.POLICIES):
        for condition in CONDITIONS:
            axis.plot(
                times,
                results[(condition, policy)]["error_norms"],
                label=condition,
            )

        axis.axvspan(
            base.OUTAGE_START,
            base.OUTAGE_END,
            color="grey",
            alpha=0.2,
        )
        axis.set(title=policy, ylabel="Position error [m]")
        axis.grid(alpha=0.3)
        axis.legend()

    axes[-1].set_xlabel("Time [s]")
    figure.suptitle(f"Paired outage comparison — seed {seed}")
    figure.tight_layout()
    figure.savefig(output / "outage_comparison.png", dpi=160)
    plt.close(figure)


def summarize_pairs(records, seeds):
    lookup = {
        (row["seed"], row["condition"], row["policy"]): row
        for row in records
    }
    report = {}

    for policy in base.POLICIES:
        policy_report = {}

        for condition in CONDITIONS:
            rows = [
                lookup[(seed, condition, policy)]
                for seed in seeds
            ]
            rmse = np.asarray([row["rmse_m"] for row in rows])

            policy_report[condition] = {
                "runs": len(rows),
                "mean_run_rmse_m": float(rmse.mean()),
                "pooled_rmse_m": float(np.sqrt(np.mean(rmse**2))),
                "median_run_rmse_m": float(np.median(rmse)),
                "worst_run_rmse_m": float(rmse.max()),
                "worst_seed": rows[int(rmse.argmax())]["seed"],
                "mean_coverage_95_percent": float(np.mean([
                    row["coverage_95_percent"] for row in rows
                ])),
                "mean_position_nees": float(np.mean([
                    row["mean_position_nees"] for row in rows
                ])),
                "mean_post_window_rmse_m": float(np.mean([
                    row["post_window_rmse_m"] for row in rows
                ])),
            }

        differences = np.array([
            lookup[(seed, "forced_outage", policy)]["rmse_m"]
            - lookup[(seed, "no_forced_outage", policy)]["rmse_m"]
            for seed in seeds
        ])

        policy_report["paired_outage_minus_no_outage"] = {
            "interpretation": (
                "Positive differences mean the forced outage worsened RMSE"
            ),
            "mean_difference_m": float(differences.mean()),
            "median_difference_m": float(np.median(differences)),
            "differences_by_seed_m": {
                str(seed): float(value)
                for seed, value in zip(seeds, differences)
            },
        }

        report[policy] = policy_report

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if args.runs <= 0 or args.start_seed < 0:
        parser.error("runs must be positive and start-seed nonnegative")

    seeds = list(range(args.start_seed, args.start_seed + args.runs))

    output = (
        Path(__file__).resolve().parent
        / "pda_outage_comparison_results"
        / f"comparison_{seeds[0]}_{seeds[-1]}"
    )
    output.mkdir(parents=True, exist_ok=True)

    write_json(output / "configuration.json", {
        "seeds": seeds,
        "dt": base.DT,
        "scans": base.SCANS,
        "detection_probability": base.PD,
        "gate_probability": base.PG,
        "measurement_covariance": base.R.tolist(),
        "clutter_intensity": base.KAPPA,
        "observation_lower": base.LOWER.tolist(),
        "observation_upper": base.UPPER.tolist(),
        "outage": [base.OUTAGE_START, base.OUTAGE_END],
        "initial_mean": [0.3, -0.2, 7.5, 0.2],
        "initial_covariance_diagonal": [1.0, 1.0, 1.0, 1.0],
        "pairing": (
            "Generate all scans once. Remove only target-originated "
            "detections during the forced-outage window."
        ),
        "tracker_visibility_information": (
            "Neither hard association nor PDA receives the outage schedule. "
            "Both retain the same fixed PD in both conditions."
        ),
        "scope": (
            "No forced outage still includes ordinary random missed detections. "
            "This new generator does not reproduce the earlier baseline seeds."
        ),
    })

    records = []

    for index, seed in enumerate(seeds, 1):
        print(
            f"\n=== Seed {seed}: {index}/{len(seeds)} ===",
            flush=True,
        )

        times, truth, paired_scans, removed = make_paired_data(seed)

        initial_filter = base.build_cv_filter()
        initial_filter.replace_state(
            np.array([0.3, -0.2, 7.5, 0.2]),
            np.diag([1.0, 1.0, 1.0, 1.0]),
        )

        seed_output = output / f"seed_{seed}"
        seed_output.mkdir(parents=True, exist_ok=True)

        write_json(seed_output / "pairing.json", {
            "seed": seed,
            "target_detections_removed": removed,
            "clutter_identical": True,
            "outside_window_scans_identical": True,
            "fingerprints": {
                condition: base.fingerprint(scans)
                for condition, scans in paired_scans.items()
            },
        })

        before = times < base.OUTAGE_START
        window = (
            (times >= base.OUTAGE_START)
            & (times < base.OUTAGE_END)
        )
        after = times >= base.OUTAGE_END
        results = {}

        for condition in CONDITIONS:
            condition_output = seed_output / condition
            condition_output.mkdir(parents=True, exist_ok=True)
            scans = paired_scans[condition]
            original_fingerprint = base.fingerprint(scans)

            for policy in base.POLICIES:
                result = base.run_policy(
                    policy, initial_filter, times, truth, scans
                )

                if base.fingerprint(scans) != original_fingerprint:
                    raise RuntimeError("A policy changed the shared scans")

                # Both conditions must behave identically before the outage.
                if condition == "forced_outage":
                    reference = results[("no_forced_outage", policy)]
                    for key in ("estimates", "position_covariances"):
                        np.testing.assert_allclose(
                            result[key][before],
                            reference[key][before],
                            rtol=1e-12,
                            atol=1e-12,
                        )

                results[(condition, policy)] = result

                metrics = base.summarize(
                    seed, policy, result, times
                )
                metrics.update({
                    "condition": condition,
                    "scan_fingerprint": original_fingerprint,
                    "pre_window_rmse_m": interval_rmse(
                        result["error_norms"], before
                    ),
                    "window_rmse_m": interval_rmse(
                        result["error_norms"], window
                    ),
                    "post_window_rmse_m": interval_rmse(
                        result["error_norms"], after
                    ),
                })

                records.append(metrics)

                np.savez_compressed(
                    condition_output / f"{policy}.npz",
                    times=times,
                    truth=truth,
                    **result,
                )
                write_json(
                    condition_output / f"{policy}_metrics.json",
                    metrics,
                )
                write_json(output / "runs.json", records)

                print(
                    f"{condition}, {policy}: "
                    f"RMSE={metrics['rmse_m']:.3f} m; "
                    f"post-window={metrics['post_window_rmse_m']:.3f} m",
                    flush=True,
                )

        if not args.no_plots:
            save_comparison_plot(
                seed_output, seed, times, results
            )

            # Plot PDA probability masses in each condition.
            figure, axes = plt.subplots(
                2, 1, figsize=(12, 7), sharex=True
            )

            for axis, condition in zip(axes, CONDITIONS):
                masses = results[
                    (condition, "pda")
                ]["association_masses"]

                for column, name in enumerate(
                    ("Null", "Genuine", "Clutter")
                ):
                    axis.plot(times, masses[:, column], label=name)

                axis.axvspan(
                    base.OUTAGE_START,
                    base.OUTAGE_END,
                    color="grey",
                    alpha=0.2,
                )
                axis.set(
                    title=condition,
                    ylabel="PDA probability",
                    ylim=(-0.02, 1.02),
                )
                axis.grid(alpha=0.3)
                axis.legend()

            axes[-1].set_xlabel("Time [s]")
            figure.tight_layout()
            figure.savefig(
                seed_output / "pda_probabilities.png",
                dpi=160,
            )
            plt.close(figure)

    report = summarize_pairs(records, seeds)
    write_json(output / "aggregate.json", report)

    print("\n=== Paired outage comparison ===")
    print(json.dumps(report, indent=2))
    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()