"""Four-car IMM-GNN / IMM-JPDA comparison; preserves baseline result files.

Place in Perception/experiments and run with python -m
Perception.experiments.imm_jpda_comparison --seeds 0 3 10 15
"""
import argparse
import copy
import csv
import hashlib
import json
from time import perf_counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Perception.experiments import gnn_four_objects as scenario
from Perception.tracking.gating import Gating
from Perception.tracking.jpda import imm_jpda_update


POLICIES = ("gnn", "jpda", "oracle_gated", "oracle_ungated")


def fingerprint(scans, origins):
    digest = hashlib.sha256()
    for measurements, labels in zip(scans, origins):
        digest.update(np.asarray([len(measurements)], dtype="<i8").tobytes())
        for measurement in measurements:
            digest.update(np.asarray(measurement.value, dtype="<f8").tobytes())
            digest.update(np.asarray(measurement.covariance, dtype="<f8").tobytes())
        digest.update(np.asarray(labels, dtype="<i8").tobytes())
    return digest.hexdigest()


def write_csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _run_hard_policy(seed, policy, times, truth, scans, origins, init_state, output):
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(init_state)
    tracks = scenario.build_tracks(truth[0].copy(), rng)
    # Separate measurement objects prevent a policy from affecting another replay.
    scans = copy.deepcopy(scans)
    gating = Gating(gate_probability=0.99, measurement_dim=2)
    count = len(tracks)
    estimates = np.zeros((len(scans), count, 2))
    probabilities = np.zeros((len(scans), count, 4))
    counts = np.zeros((count, 4), dtype=int)  # correct, other, clutter, miss
    generated = np.zeros(count, dtype=int)
    retained = np.zeros(count, dtype=int)
    decisions, candidates = [], []

    for k, measurements in enumerate(scans):
        for track in tracks:
            track.predict(scenario.DT)
        distances, valid = gating.validate(tracks, measurements)
        labels = origins[k]
        if policy == "gnn":
            matches, _, _, _ = scenario.associate_retained_candidates(
                tracks, measurements, distances, valid, scenario.CLUTTER_INTENSITY
            )
        else:
            matches = [
                (int(origin), j) for j, origin in enumerate(labels)
                if origin >= 0 and (policy == "oracle_ungated" or valid[origin, j])
            ]
        selected = dict(matches)
        if len(selected) != len(matches) or len({j for _, j in matches}) != len(matches):
            raise RuntimeError("Nonexclusive assignment")

        for i, track in enumerate(tracks):
            prior_mean, prior_covariance = track.combine_estimates()
            prior_mean = prior_mean.copy()
            prior_covariance = prior_covariance.copy()
            genuine = np.flatnonzero(labels == i)
            if len(genuine) > 1:
                raise RuntimeError("Scenario violates point-object assumption")
            target = int(genuine[0]) if len(genuine) else None
            generated[i] += int(target is not None)
            retained[i] += int(target is not None and valid[i, target])
            chosen = selected.get(i)
            delta_by_column = {}
            # Log all gated candidates plus genuine/selected detections outside gate.
            columns = set(np.flatnonzero(valid[i]).tolist())
            if target is not None:
                columns.add(target)
            if chosen is not None:
                columns.add(chosen)
            for j in sorted(columns):
                diagnostic = track.innovation_diagnostics(
                    measurements[j].value, R=measurements[j].covariance
                )
                logq = float(diagnostic.log_likelihood)
                # Match cost minus (miss cost + unassigned-detection cost).
                delta = float(-np.log(scenario.PD) - logq
                              + np.log1p(-scenario.PD)
                              + np.log(scenario.CLUTTER_INTENSITY))
                delta_by_column[j] = delta
                candidates.append(dict(
                    scan=k + 1, time=float(times[k + 1]), track=i, column=j,
                    origin=int(labels[j]), in_gate=bool(valid[i, j]),
                    selected=bool(j == chosen), nis=float(distances[i, j]),
                    log_predictive_likelihood=logq, delta_cost=delta,
                ))

            prior_error = float(np.linalg.norm(prior_mean[:2] - truth[k + 1, i, :2]))
            prior_std = float(np.sqrt(max(0.0, np.linalg.eigvalsh(prior_covariance[:2, :2]).max())))
            if chosen is None:
                counts[i, 3] += 1
                origin = None
            else:
                origin = int(labels[chosen])
                counts[i, 0 if origin == i else (2 if origin == -1 else 1)] += 1
                track.update(measurements[chosen].value, R=measurements[chosen].covariance)
            mean, covariance = track.combine_estimates()
            estimates[k, i] = mean[:2]
            probabilities[k, i] = track.mode_probabilities.copy()
            error = float(np.linalg.norm(mean[:2] - truth[k + 1, i, :2]))
            decisions.append(dict(
                scan=k + 1, time=float(times[k + 1]), track=i,
                genuine_column=target, genuine_in_gate=(bool(valid[i, target]) if target is not None else None),
                genuine_nis=(float(distances[i, target]) if target is not None else None),
                gated_candidates=int(valid[i].sum()), selected_column=chosen,
                selected_origin=origin,
                selected_nis=(float(distances[i, chosen]) if chosen is not None else None),
                selected_delta_cost=delta_by_column.get(chosen),
                prior_error_m=prior_error, posterior_error_m=error,
                prior_position_std_m=prior_std,
                posterior_position_std_m=float(np.sqrt(max(0.0, np.linalg.eigvalsh(covariance[:2, :2]).max()))),
            ))
        if (k + 1) % 25 == 0:
            print(f"seed {seed}, {policy}: {k + 1}/{len(scans)}", flush=True)

    errors = np.linalg.norm(estimates - truth[1:, :, :2], axis=2)
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    if not np.all(np.isfinite(estimates)):
        raise RuntimeError("Nonfinite estimates")
    assert np.all(counts.sum(axis=1) == len(scans))
    first_over_5 = [float(times[1:][np.flatnonzero(errors[:, i] > 5)[0]])
                    if np.any(errors[:, i] > 5) else None for i in range(count)]
    summary = dict(seed=seed, policy=policy, rmse_per_object=rmse.tolist(),
                   overall_rmse=float(np.sqrt(np.mean(errors**2))),
                   maximum_error_m=float(errors.max()),
                   correct_updates=counts[:, 0].tolist(),
                   other_object_updates=counts[:, 1].tolist(),
                   clutter_updates=counts[:, 2].tolist(),
                   unmatched=counts[:, 3].tolist(),
                   generated=generated.tolist(), retained=retained.tolist(),
                   first_error_over_5m_s=first_over_5)
    folder = output / f"seed_{seed}" / policy
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "decisions.csv", decisions)
    write_csv(folder / "candidates.csv", candidates)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(folder / "results.npz", times=times, truth=truth,
                        estimates=estimates, mode_probabilities=probabilities,
                        errors=errors)
    return summary, estimates, errors



def _run_jpda_policy(seed, times, truth, scans, origins, init_state, output):
    """Use the original scenario and RNG state; labels are evaluation-only.

    Uses the baseline's constant-PD, full-region likelihood approximation.
    Finite field-of-view censoring and scripted outage awareness are not added.
    """
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(init_state)
    tracks = scenario.build_tracks(truth[0].copy(), rng)
    scans = copy.deepcopy(scans)
    gating = Gating(gate_probability=0.99, measurement_dim=2)
    steps, count = len(scans), len(tracks)
    mode_count = len(tracks[0].filters)
    estimates = np.zeros((steps, count, 2))
    mode_probabilities = np.zeros((steps, count, mode_count))
    position_covariances = np.zeros((steps, count, 2, 2))
    masses = np.zeros((steps, count, 4))  # null, own, other, clutter
    generated = np.zeros(count, dtype=int)
    retained = np.zeros(count, dtype=int)
    event_counts = np.zeros(steps, dtype=int)
    stage_seconds = np.zeros((steps, 3))
    candidate_counts = np.zeros((steps, count), dtype=int)
    decisions, candidates = [], []
    for k, measurements in enumerate(scans):
        start = perf_counter()
        for track in tracks:
            track.predict(scenario.DT)
        predicted_at = perf_counter()
        distances, valid = gating.validate(tracks, measurements)
        gated_at = perf_counter()
        priors = [track.state_snapshot() for track in tracks]
        beta, events, event_probabilities = imm_jpda_update(
            tracks, measurements, valid,
            detection_probability=scenario.PD,
            clutter_intensity=scenario.CLUTTER_INTENSITY,
        )
        updated_at = perf_counter()
        stage_seconds[k] = (predicted_at-start, gated_at-predicted_at,
                            updated_at-gated_at)
        event_counts[k] = len(events)
        np.testing.assert_allclose(beta.sum(axis=1), np.ones(count), atol=1e-10)
        if np.any(beta[:, 1:].sum(axis=0) > 1. + 1e-10):
            raise RuntimeError("JPDA measurement exclusivity violated")
        labels = np.asarray(origins[k])
        for i, track in enumerate(tracks):
            genuine = np.flatnonzero(labels == i)
            if genuine.size > 1:
                raise RuntimeError("Point-object assumption violated")
            target = int(genuine[0]) if genuine.size else None
            generated[i] += int(target is not None)
            retained[i] += int(target is not None and valid[i, target])
            candidate_counts[k, i] = int(valid[i].sum())
            masses[k, i] = [
                beta[i, 0],
                beta[i, 1:][labels == i].sum(),
                beta[i, 1:][(labels >= 0) & (labels != i)].sum(),
                beta[i, 1:][labels == -1].sum(),
            ]
            state = track.state_snapshot()
            estimates[k, i] = state.x[:2]
            position_covariances[k, i] = state.P[:2, :2]
            mode_probabilities[k, i] = track.mode_probabilities
            prior = priors[i]
            decisions.append(dict(
                scan=k+1, time=float(times[k+1]), track=i,
                genuine_column=target,
                genuine_in_gate=bool(valid[i,target]) if target is not None else None,
                genuine_nis=float(distances[i,target]) if target is not None else None,
                gated_candidates=int(valid[i].sum()),
                null_probability=float(masses[k,i,0]),
                genuine_probability=float(masses[k,i,1]),
                other_object_probability=float(masses[k,i,2]),
                clutter_probability=float(masses[k,i,3]),
                prior_error_m=float(np.linalg.norm(prior.x[:2]-truth[k+1,i,:2])),
                posterior_error_m=float(np.linalg.norm(state.x[:2]-truth[k+1,i,:2])),
                joint_event_count=len(events),
                largest_joint_event_probability=float(event_probabilities.max()),
            ))
            columns=set(np.flatnonzero(valid[i]).tolist())
            if target is not None:
                columns.add(target)
            for j in sorted(columns):
                candidates.append(dict(
                    scan=k+1, time=float(times[k+1]), track=i, column=j,
                    origin=int(labels[j]), in_gate=bool(valid[i,j]),
                    nis=float(distances[i,j]),
                    association_probability=float(beta[i,j+1]),
                ))
        if (k+1) % 25 == 0:
            print(f"seed {seed}, jpda: {k+1}/{steps}; events={len(events)}", flush=True)
    errors = np.linalg.norm(estimates-truth[1:,:,:2], axis=2)
    if not np.all(np.isfinite(estimates)):
        raise RuntimeError("Nonfinite JPDA estimates")
    first_over_5 = [float(times[1:][np.flatnonzero(errors[:,i]>5)[0]])
                    if np.any(errors[:,i]>5) else None for i in range(count)]
    summary = dict(
        seed=seed, policy="jpda",
        rmse_per_object=np.sqrt(np.mean(errors**2,axis=0)).tolist(),
        overall_rmse=float(np.sqrt(np.mean(errors**2))),
        maximum_error_m=float(errors.max()),
        generated=generated.tolist(), retained=retained.tolist(),
        first_error_over_5m_s=first_over_5,
        mean_association_mass=dict(zip(
            ("null", "genuine", "other_object", "clutter"),
            masses.mean(axis=(0,1)).tolist())),
        mean_event_count=float(event_counts.mean()),
        maximum_event_count=int(event_counts.max()),
        mean_stage_time_ms=dict(zip(
            ("prediction", "gating", "association_update"),
            (1000*stage_seconds.mean(axis=0)).tolist())),
        mean_total_stage_time_ms=float(1000*stage_seconds.sum(axis=1).mean()),
    )
    folder=output/f"seed_{seed}"/"jpda"
    folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/"decisions.csv",decisions)
    write_csv(folder/"candidates.csv",candidates)
    np.savez_compressed(
        folder/"results.npz",times=times,truth=truth,estimates=estimates,
        mode_probabilities=mode_probabilities,errors=errors,
        position_covariances=position_covariances,association_mass=masses,
        event_counts=event_counts,candidate_counts=candidate_counts,
        stage_seconds=stage_seconds,
    )
    (folder/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    figure,axes=plt.subplots(count,1,figsize=(13,3*count),squeeze=False)
    for i,axis in enumerate(axes[:,0]):
        for j,label in enumerate(("Null","Own target","Other target","Clutter")):
            axis.plot(times[1:],masses[:,i,j],label=label)
        for begin,end in scenario.OCCLUSIONS[i]:
            axis.axvspan(begin,end,color="grey",alpha=.2)
        axis.set(title=f"Track {i}",ylabel="Association mass",ylim=(-.02,1.02))
        axis.grid(alpha=.3)
        axis.legend(fontsize=8)
    axes[-1,0].set_xlabel("Time [s]")
    figure.tight_layout()
    figure.savefig(folder/"association_mass.png",dpi=160)
    plt.close(figure)
    return summary,estimates,errors


def run_policy(seed, policy, times, truth, scans, origins, init_state, output):
    if policy == "jpda":
        return _run_jpda_policy(seed,times,truth,scans,origins,init_state,output)
    return _run_hard_policy(seed,policy,times,truth,scans,origins,init_state,output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    if any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be nonnegative")
    output = Path(__file__).resolve().parent / "imm_jpda_comparison_results"
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in args.seeds:
        children = np.random.SeedSequence(seed).spawn(3)
        truth_rng, init_rng, measurement_rng = [np.random.default_rng(child) for child in children]
        times, truth, _, _ = scenario.generate_truth(truth_rng)
        scans, origins = scenario.generate_scans(
            truth, scenario.OBSERVATION_LOWER.copy(),
            scenario.OBSERVATION_UPPER.copy(), measurement_rng,
        )
        init_state = copy.deepcopy(init_rng.bit_generator.state)
        scan_hash = fingerprint(scans, origins)
        outcomes = {}
        for policy in POLICIES:
            outcomes[policy] = run_policy(
                seed, policy, times, truth, scans, origins, init_state, output
            )
            if fingerprint(scans, origins) != scan_hash:
                raise RuntimeError("Shared scan data changed")
            summary = outcomes[policy][0]
            summary["scan_fingerprint"] = scan_hash
            (output / f"seed_{seed}" / policy / "metrics.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8")
            reports.append(summary)
            print(f"seed={seed} {policy}: RMSE={summary['overall_rmse']:.3f} m; "
                  f"per object={np.round(summary['rmse_per_object'], 3)}", flush=True)

        # Check that the replay actually reproduces the old baseline when available.
        baseline = Path(scenario.__file__).resolve().parent / "gnn_driving_stress_results" / f"seed_{seed}" / "results.npz"
        comparison = {"available": baseline.is_file()}
        if baseline.is_file():
            with np.load(baseline) as old:
                for key, value in (("times", times), ("truth", truth),
                                   ("estimates", outcomes["gnn"][1])):
                    matches = old[key].shape == value.shape and np.allclose(
                        old[key], value, rtol=1e-9, atol=1e-9
                    )
                    comparison[key + "_matches"] = bool(matches)
            if not all(value for key, value in comparison.items() if key.endswith("_matches")):
                raise RuntimeError("Saved GNN baseline differs. Inspect code/configuration before interpreting the comparison.")
        folder = output / f"seed_{seed}"
        (folder / "replay_check.json").write_text(json.dumps(dict(
            scan_fingerprint=scan_hash, baseline_comparison=comparison,
            identical_policy_inputs=True,
        ), indent=2))
        fig, axes = plt.subplots(len(truth[0]), 2, figsize=(15, 13))
        for i in range(len(truth[0])):
            axes[i, 0].plot(truth[:, i, 0], truth[:, i, 1], "k", label="Truth")
            for policy in POLICIES:
                _, estimates, errors = outcomes[policy]
                axes[i, 0].plot(estimates[:, i, 0], estimates[:, i, 1], "--", label=policy)
                axes[i, 1].plot(times[1:], errors[:, i], label=policy)
            for start, end in scenario.OCCLUSIONS[i]:
                axes[i, 1].axvspan(start, end, color="grey", alpha=0.2)
            axes[i, 0].set(xlabel="World x [m]", ylabel=f"Track {i}: y [m]")
            axes[i, 0].set_aspect("equal", adjustable="datalim")
            axes[i, 1].set(xlabel="Time [s]", ylabel="Position error [m]")
            for ax in axes[i]:
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8)
        fig.suptitle(f"Seed {seed}: matched inputs; grey = scripted outage")
        fig.tight_layout()
        fig.savefig(folder / "comparison.png", dpi=160)
        plt.close(fig)
        (output / "summary.json").write_text(json.dumps(reports, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
