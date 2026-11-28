from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import json
from time import perf_counter

from Perception.experiments.imm_setup import build_imm
from Perception.tracking.association import associate_gnn
from Perception.tracking.gating import Gating


DT = 0.1
DURATION = 25.0
SEED = 42

PD = 0.9
R = np.diag([0.7**2, 0.7**2])

NUMBER_OF_OBJECTS = 4
MODE_NAMES = ("CV", "CA", "CTRV", "CTRA")

# Uniform background clutter intensity, per m² per scan.
CLUTTER_INTENSITY = 0.002

# Fixed observation region: 300 × 300 m.
OBSERVATION_LOWER = np.array([-150.0, -150.0])
OBSERVATION_UPPER = np.array([150.0, 150.0])

CLUTTER_MEAN = (
    CLUTTER_INTENSITY
    * np.prod(OBSERVATION_UPPER - OBSERVATION_LOWER)
)

# Scripted visibility outages.
# These are used by the simulator, not supplied to association.
OCCLUSIONS = {
    0: [(6.0, 7.0)],
    1: [(11.0, 12.5)],
    2: [(6.5, 7.5)],
    3: [(16.0, 17.0)],
}



def generate_truth(rng):
    """Four maneuvering vehicles near an intersection.

    State: [px, py, speed, heading].

    This is a scripted traffic-like stress test, not a traffic simulator:
    collision avoidance and road-rule compliance are not enforced.
    """
    times = np.arange(0.0, DURATION + DT / 2, DT)
    truth = np.zeros((len(times), NUMBER_OF_OBJECTS, 4))

    truth[0] = [
        [-45.0, -1.8, 6.0, 0.0],           # Eastbound leader.
        [-58.0, -1.8, 6.5, 0.0],           # Eastbound follower.
        [1.8, -45.0, 6.0, np.pi / 2],      # Northbound.
        [-1.8, 50.0, 6.5, -np.pi / 2],     # Southbound.
    ]

    # Each tuple:
    # (end time, longitudinal acceleration, turn rate).
    #
    # Changes in acceleration/turn rate are abrupt deliberately:
    # the tracker is not told when they happen.
    programs = [
        [
            (3.0, 0.0, 0.0),
            (5.0, -0.8, 0.0),
            (8.0, 0.5, 0.0),
            (11.0, 0.0, 0.0),
            (13.0, 0.3, 0.12),
            (15.0, 0.0, -0.12),
            (18.0, -0.8, 0.0),
            (21.0, 0.7, 0.0),
            (25.0, 0.0, 0.0),
        ],
        [
            (3.5, 0.0, 0.0),
            (5.5, -0.6, 0.0),
            (8.0, 0.5, 0.0),
            (9.5, 0.0, 0.16),
            (11.0, 0.0, -0.16),
            (14.0, 0.4, 0.0),
            (17.0, -0.7, 0.0),
            (20.0, 0.6, 0.0),
            (25.0, 0.0, 0.0),
        ],
        [
            (4.0, 0.0, 0.0),
            (6.0, -0.7, 0.0),
            (9.0, 0.4, 0.0),
            (14.0, 0.0, -np.pi / 10),
            (17.0, 0.6, 0.0),
            (20.0, -0.8, 0.0),
            (25.0, 0.0, 0.0),
        ],
        [
            (3.0, 0.0, 0.0),
            (5.0, -0.8, 0.0),
            (8.0, 0.4, 0.0),
            (13.0, 0.0, -np.pi / 10),
            (16.0, 0.5, 0.0),
            (19.0, -0.7, 0.0),
            (22.0, 0.5, 0.0),
            (25.0, 0.0, 0.0),
        ],
    ]

    labels = np.empty(
        (len(times) - 1, NUMBER_OF_OBJECTS),
        dtype=int,
    )
    schedules = [[] for _ in range(NUMBER_OF_OBJECTS)]

    for i, program in enumerate(programs):
        segment_index = 0
        start_time = 0.0

        for end_time, acceleration, turn_rate in program:
            if acceleration == 0.0:
                mode = 0 if turn_rate == 0.0 else 2
            else:
                mode = 1 if turn_rate == 0.0 else 3

            schedules[i].append({
                "start": start_time,
                "end": end_time,
                "mode": MODE_NAMES[mode],
                "acceleration": acceleration,
                "turn_rate": turn_rate,
            })
            start_time = end_time

        for k in range(1, len(times)):
            midpoint_time = (times[k - 1] + times[k]) / 2

            while midpoint_time >= program[segment_index][0]:
                segment_index += 1

            _, acceleration, turn_rate = program[segment_index]

            if acceleration == 0.0:
                mode = 0 if turn_rate == 0.0 else 2
            else:
                mode = 1 if turn_rate == 0.0 else 3

            state = truth[k - 1, i].copy()
            sub_dt = DT / 10

            for _ in range(10):
                px, py, speed, heading = state

                midpoint_speed = speed + acceleration * sub_dt / 2
                midpoint_heading = heading + turn_rate * sub_dt / 2

                state = np.array([
                    px + midpoint_speed
                    * np.cos(midpoint_heading) * sub_dt,
                    py + midpoint_speed
                    * np.sin(midpoint_heading) * sub_dt,
                    speed + acceleration * sub_dt,
                    heading + turn_rate * sub_dt,
                ])

            if state[2] <= 0:
                raise RuntimeError("Scenario produced nonpositive speed")

            truth[k, i] = state
            labels[k - 1, i] = mode

    return times, truth, labels, schedules


def build_tracks(initial_truth, rng):
    """Supply four initialized tracks; no true motion labels are used."""
    tracks = []

    for px, py, speed, heading in initial_truth:
        common_mean = np.array([
            px,
            py,
            speed * np.cos(heading),
            speed * np.sin(heading),
            0.0,
            0.0,
        ])

        common_mean[:2] += rng.normal(0.0, 0.5, size=2)
        common_mean[2:4] += rng.normal(0.0, 0.5, size=2)

        common_covariance = np.diag([
            0.7**2, 0.7**2,
            1.0**2, 1.0**2,
            1.5**2, 1.5**2,
        ])

        imm = build_imm()

        for adapter in imm.filters:
            native = adapter.to_native(
                common_mean,
                common_covariance,
            )
            adapter.replace_state(native.x, native.P)

        tracks.append(imm)

    return tracks


def generate_scans(truth, lower, upper, rng):
    scans = []
    scan_origins = []

    for scan_index, states in enumerate(truth[1:]):
        t = (scan_index + 1) * DT

        values = []
        origins = []

        for object_index, state in enumerate(states):
            hidden = any(
                start <= t < end
                for start, end in OCCLUSIONS[object_index]
            )

            inside = np.all(state[:2] >= lower) and np.all(
                state[:2] <= upper
            )

            if hidden or not inside:
                continue

            if rng.random() < PD:
                value = (
                    state[:2]
                    + rng.multivariate_normal(np.zeros(2), R)
                )

                # Observations are retained only inside the sensor region.
                if np.all(value >= lower) and np.all(value <= upper):
                    values.append(value)
                    origins.append(object_index)

        clutter_count = rng.poisson(CLUTTER_MEAN)

        for value in rng.uniform(
            lower, upper, size=(clutter_count, 2)
        ):
            values.append(value)
            origins.append(-1)

        order = rng.permutation(len(values))

        scans.append([
            SimpleNamespace(
                value=np.array(values[j], dtype=float),
                covariance=R.copy(),
            )
            for j in order
        ])

        scan_origins.append(
            np.array([origins[j] for j in order], dtype=int)
        )

    return scans, scan_origins

def associate_retained_candidates(
    tracks,
    measurements,
    distances,
    valid,
    kappa,
):
    retained_indices = np.flatnonzero(np.any(valid, axis=0))

    if retained_indices.size == 0:
        return (
            [],
            list(range(len(tracks))),
            list(range(len(measurements))),
            float(
                len(tracks) * -np.log1p(-PD)
                + len(measurements) * -np.log(kappa)
            ),
        )

    retained_measurements = [
        measurements[int(j)] for j in retained_indices
    ]

    class SnapshotGating:
        def validate(self, supplied_tracks, supplied_measurements):
            return (
                distances[:, retained_indices].copy(),
                valid[:, retained_indices].copy(),
            )

    matches, unmatched_tracks, _, retained_cost = associate_gnn(
        tracks=tracks,
        measurements=retained_measurements,
        gating=SnapshotGating(),
        cost_policy="probabilistic",
        detection_probabilities=np.full(len(tracks), PD),
        clutter_intensities=np.full(
            len(retained_measurements), kappa
        ),
    )

    global_matches = [
        (i, int(retained_indices[j]))
        for i, j in matches
    ]

    used = {j for _, j in global_matches}

    unassigned = [
        j for j in range(len(measurements))
        if j not in used
    ]

    discarded_count = (
        len(measurements) - len(retained_measurements)
    )
    total_cost = (
        retained_cost + discarded_count * -np.log(kappa)
    )

    return (
        global_matches,
        unmatched_tracks,
        unassigned,
        float(total_cost),
    )


def main(seed=SEED, save_plots=True):
    started = perf_counter()
    child_seeds = np.random.SeedSequence(seed).spawn(3)

    truth_rng, initialization_rng, measurement_rng = [
        np.random.default_rng(child_seed)
        for child_seed in child_seeds
    ]

    times, truth, labels, schedules = generate_truth(truth_rng)

    # Fixed simulated observation region containing all truth positions.
    # Its construction is experiment setup, not association evidence.
    lower = OBSERVATION_LOWER.copy()
    upper = OBSERVATION_UPPER.copy()

    area = float(np.prod(upper - lower))
    kappa = CLUTTER_INTENSITY

    if np.any(truth[:, :, :2] < lower) or np.any(
        truth[:, :, :2] > upper
    ):
        raise RuntimeError(
            "A truth trajectory leaves the configured observation region"
        )

    ambiguous_scans = 0
    shared_detection_count = 0
    maximum_candidates_per_track = 0
    minimum_separation = np.inf

    scans, origins_by_scan = generate_scans(
        truth, lower, upper, measurement_rng
    )

    tracks = build_tracks(truth[0], initialization_rng)

    gating = Gating(
        gate_probability=0.99,
        measurement_dim=2,
    )

    estimates = np.zeros(
        (len(scans), NUMBER_OF_OBJECTS, 2)
    )
    probabilities = np.zeros(
        (len(scans), NUMBER_OF_OBJECTS, 4)
    )

    correct = np.zeros(NUMBER_OF_OBJECTS, dtype=int)
    wrong_object = np.zeros(NUMBER_OF_OBJECTS, dtype=int)
    clutter_updates = np.zeros(NUMBER_OF_OBJECTS, dtype=int)
    missed = np.zeros(NUMBER_OF_OBJECTS, dtype=int)

    generated = np.zeros(NUMBER_OF_OBJECTS, dtype=int)
    retained = np.zeros(NUMBER_OF_OBJECTS, dtype=int)

    for scan_index, measurements in enumerate(scans):
        for track in tracks:
            track.predict(DT)

        # Diagnostics use the same pre-association predictions.

        distances, valid = gating.validate(
            tracks, measurements
        )

        shared = int(np.count_nonzero(
            np.sum(valid, axis=0) > 1
        ))
        shared_detection_count += shared
        ambiguous_scans += int(shared > 0)

        maximum_candidates_per_track = max(
            maximum_candidates_per_track,
            int(np.max(np.sum(valid, axis=1))),
        )

        matches, unmatched_tracks, unassigned, cost = (
            associate_retained_candidates(
                tracks,
                measurements,
                distances,
                valid,
                kappa,
            )
        )

        current_positions = truth[scan_index + 1, :, :2]

        for a in range(NUMBER_OF_OBJECTS):
            for b in range(a + 1, NUMBER_OF_OBJECTS):
                separation = np.linalg.norm(
                    current_positions[a] - current_positions[b]
                )
                minimum_separation = min(
                    minimum_separation, separation
                )
        assert len({i for i, _ in matches}) == len(matches)
        assert len({j for _, j in matches}) == len(matches)

        # Ground truth is accessed only after association for evaluation.
        origins = origins_by_scan[scan_index]

        for j, origin in enumerate(origins):
            if origin >= 0:
                generated[origin] += 1
                retained[origin] += int(valid[origin, j])

        for i, j in matches:
            assert valid[i, j]

            tracks[i].update(
                measurements[j].value,
                R=measurements[j].covariance,
            )

            if origins[j] == i:
                correct[i] += 1
            elif origins[j] == -1:
                clutter_updates[i] += 1
            else:
                wrong_object[i] += 1

        # No measurement update for unmatched tracks.
        for i in unmatched_tracks:
            missed[i] += 1

        for i, track in enumerate(tracks):
            mean, _ = track.combine_estimates()
            estimates[scan_index, i] = mean[:2]
            probabilities[scan_index, i] = (
                track.mode_probabilities.copy()
            )

        if (scan_index + 1) % 25 == 0:
            print(
                f"Scan {scan_index + 1}/{len(scans)}",
                flush=True,
            )

    # Fixed initial identity correspondence: swapping IDs is penalized.
    errors = estimates - truth[1:, :, :2]
    error_norms = np.linalg.norm(errors, axis=2)
    rmse = np.sqrt(np.mean(error_norms**2, axis=0))

    print(
        f"Scans with shared gated detections: "
        f"{ambiguous_scans}/{len(scans)}"
    )
    print(
        f"Total shared gated detections: "
        f"{shared_detection_count}"
    )
    print(
        f"Maximum candidates for one track: "
        f"{maximum_candidates_per_track}"
    )
    print(
        f"Minimum simultaneous object separation: "
        f"{minimum_separation:.2f} m"
    )

    print(f"\nSeed: {seed}")
    print(f"Observation area: {area:.1f} m²")
    print(f"Clutter intensity: {kappa:.6f} per m² per scan")

    for i in range(NUMBER_OF_OBJECTS):
        acceptance = (
            100.0 * retained[i] / generated[i]
            if generated[i] else float("nan")
        )

        print(
            f"Object {i}: RMSE={rmse[i]:.3f} m, "
            f"correct={correct[i]}, "
            f"other-object updates={wrong_object[i]}, "
            f"clutter updates={clutter_updates[i]}, "
            f"unmatched={missed[i]}, "
            f"gate acceptance={acceptance:.1f}%"
        )

        assert (
            correct[i]
            + wrong_object[i]
            + clutter_updates[i]
            + missed[i]
            == len(scans)
        )

    output_dir = (
        Path(__file__).resolve().parent
        / "gnn_driving_stress_results"
        / f"seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "seed": int(seed),
        "rmse_per_object": rmse.tolist(),
        "overall_rmse": float(np.sqrt(np.mean(error_norms**2))),
        "maximum_position_error": float(np.max(error_norms)),
        "correct_updates": int(np.sum(correct)),
        "other_object_updates": int(np.sum(wrong_object)),
        "clutter_updates": int(np.sum(clutter_updates)),
        "unmatched": int(np.sum(missed)),
        "generated_target_detections": int(np.sum(generated)),
        "retained_target_detections": int(np.sum(retained)),
        "ambiguous_scans": int(ambiguous_scans),
        "shared_detection_count": int(shared_detection_count),
        "scans": len(scans),
        "objects": NUMBER_OF_OBJECTS,
        "tracking_runtime_seconds": float(perf_counter() - started),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "motion_schedule.json").write_text(
        json.dumps(schedules, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        output_dir / "results.npz",
        times=times, truth=truth, estimates=estimates,
        mode_probabilities=probabilities, motion_labels=labels,
        position_rmse=rmse, correct_updates=correct,
        other_object_updates=wrong_object, clutter_updates=clutter_updates,
        unmatched_scans=missed, seed=seed,
        measurement_covariance=R, detection_probability=PD,
        clutter_mean=CLUTTER_MEAN, observation_lower=lower,
        observation_upper=upper,
    )
    if not save_plots:
        return summary

    colors = plt.get_cmap("tab10").colors

    fig, axes = plt.subplots(2, 1, figsize=(12, 12))

    for i in range(NUMBER_OF_OBJECTS):
        color = colors[i]

        axes[0].plot(
            truth[:, i, 0],
            truth[:, i, 1],
            color=color,
            label=f"Object {i} truth",
        )
        axes[0].plot(
            estimates[:, i, 0],
            estimates[:, i, 1],
            "--",
            color=color,
            label=f"Track {i}",
        )
        axes[0].scatter(
            truth[0, i, 0],
            truth[0, i, 1],
            color=color,
            marker="s",
        )

        axes[1].plot(
            times[1:],
            error_norms[:, i],
            color=color,
            label=f"Track {i}",
        )

    axes[0].set(
        title="Four objects: intersection, maneuvers and outages",
        xlabel="World x [m]",
        ylabel="World y [m]",
    )
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].legend(ncol=2)
    axes[1].set(
        xlabel="Time [s]",
        ylabel="Position error [m]",
        title="Error relative to each track's initial identity",
    )
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout()
    trajectory_path = output_dir / "tracking.png"
    fig.savefig(trajectory_path, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(
        NUMBER_OF_OBJECTS, 2,
        figsize=(15, 12),
        sharex=True,
    )

    for i in range(NUMBER_OF_OBJECTS):
        axes[i, 0].step(
            times[1:],
            labels[:, i],
            where="post",
            color=colors[i],
        )
        axes[i, 0].set_yticks(range(4))
        axes[i, 0].set_yticklabels(MODE_NAMES)
        axes[i, 0].set_ylabel(f"Object {i}")

        for mode, name in enumerate(MODE_NAMES):
            axes[i, 1].plot(
                times[1:],
                probabilities[:, i, mode],
                label=name,
            )

        axes[i, 1].set_ylim(0.0, 1.0)

        for ax in axes[i]:
            ax.grid(alpha=0.3)

    axes[0, 0].set_title("Simulator motion segments")
    axes[0, 1].set_title("IMM posterior mode probabilities")
    axes[0, 1].legend(ncol=4)

    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [s]")

    fig.tight_layout()
    mode_path = output_dir / "motion_modes.png"
    fig.savefig(mode_path, dpi=180)
    plt.close(fig)

    print(f"\nTracking graph: {trajectory_path}")
    print(f"Motion graph: {mode_path}")
    print(f"Results saved to: {output_dir}")

    return summary


if __name__ == "__main__":
    main()