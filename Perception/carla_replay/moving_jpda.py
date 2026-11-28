"""Moving-ego CARLA radar replay with IMM-JPDA and automatic lifecycle."""
"""Moving-ego CARLA radar replay with IMM-JPDA and automatic lifecycle."""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from .birth_motion import birth_motion_evidence
from Perception.tracking.birth import HistoryCandidatePool
from Perception.tracking.gating import Gating
from Perception.tracking.lifecycle import (
    CountingLifecycle,
    LifecycleConfig,
)
from Perception.tracking.multi_target import (
    JPDATracker,
    association_components,
)

from .pipeline import Config, RadarFrame, read_csv
from .motion_compare import build_estimator
from .moving_geometry import PlanarSensorGeometry
from .moving_detections import build_moving_detections


def load_recording(dataset):
    """Load operational observations/ego geometry only; no target truth."""
    dataset = Path(dataset).expanduser()
    metadata = json.loads((dataset / "metadata.json").read_text())

    if metadata.get("status") != "complete":
        raise ValueError("Recording is not marked complete")
    if metadata.get("schema") != "carla_moving_ego_long_v3":
        raise ValueError("Unexpected recording schema")

    frames = read_csv(dataset / "frames.csv")
    poses = read_csv(dataset / "sensor_poses.csv")
    kinematics = read_csv(dataset / "ego_kinematics.csv")

    if not frames or not (
        len(frames) == len(poses) == len(kinematics)
        == metadata["recorded_frames"]
    ):
        raise ValueError("Frame counts disagree")

    times = np.array([float(row["timestamp_s"]) for row in frames])
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid observation timestamps")

    indices = {int(row["frame"]): i for i, row in enumerate(frames)}
    if len(indices) != len(frames):
        raise ValueError("Duplicate frame IDs")

    groups = [[] for _ in frames]
    point_count = 0

    # Stream the larger points file.
    with (dataset / "points.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            frame_id = int(row["frame"])
            if frame_id not in indices:
                raise ValueError("Point belongs to an unknown frame")

            i = indices[frame_id]
            if abs(float(row["timestamp_s"]) - times[i]) > 1e-8:
                raise ValueError("Point timestamp mismatch")

            point = [
                float(row[key])
                for key in (
                    "range_m",
                    "azimuth_rad",
                    "elevation_rad",
                    "radial_velocity_mps",
                )
            ]
            if not np.all(np.isfinite(point)) or point[0] <= 0:
                raise ValueError("Invalid radar return")

            groups[i].append(point)
            point_count += 1

    if point_count != metadata["recorded_points"]:
        raise ValueError("Recorded point count mismatch")

    result = []
    for i, (frame, pose, motion) in enumerate(
        zip(frames, poses, kinematics)
    ):
        frame_id = int(frame["frame"])

        if frame_id != int(pose["frame"]):
            raise ValueError("Pose frame mismatch")

        geometry = PlanarSensorGeometry.from_rows(pose, motion)
        if abs(geometry.timestamp_s - times[i]) > 1e-8:
            raise ValueError("Geometry timestamp mismatch")

        points = np.asarray(groups[i], dtype=float).reshape(-1, 4)
        if len(points) != int(frame["point_count"]):
            raise ValueError("Per-frame point count mismatch")

        result.append((
            RadarFrame(frame_id, times[i], points),
            geometry,
        ))

    return metadata, result


def diagnostic_bank_snapshot(bank):
    """Detached native/common beliefs; no prediction or update is performed."""
    def state_record(state):
        return {"mean": np.asarray(state.x).tolist(),
                "covariance": np.asarray(state.P).tolist()}
    return {
        "common": state_record(bank.state_snapshot()),
        "mode_probabilities": np.asarray(bank.mode_probabilities).tolist(),
        "transition_matrix": np.asarray(bank.transition_matrix).tolist(),
        "modes": [
            {"state_space": list(adapter.state_space),
             "native": state_record(adapter.state_snapshot()),
             "common": state_record(adapter.common_state())}
            for adapter in bank.filters
        ],
    }


def diagnostic_distances(distances):
    """Forbidden/nonfinite entries are null in strict JSON."""
    return [[float(value) if np.isfinite(value) else None for value in row]
            for row in np.asarray(distances)]


class ReplayGating:
    """Guard exact JPDA enumeration before generating joint events."""

    def __init__(self, *, max_event_bound):
        self.gate = Gating(
            gate_probability=0.99,
            measurement_dim=3,
        )
        self.max_event_bound = max_event_bound

    def validate(self, banks, measurements):
        distances, validation = self.gate.validate(banks, measurements)

        for track_indices, measurement_indices in association_components(
            validation
        ):
            local_gate = validation[np.ix_(
                track_indices, measurement_indices
            )]

            bound = 1
            for count in local_gate.sum(axis=1):
                bound *= 1 + int(count)

                if bound > self.max_event_bound:
                    raise RuntimeError(
                        "One connected JPDA component exceeds the "
                        f"conservative event bound {self.max_event_bound}: "
                        f"{len(track_indices)} tracks, "
                        f"{len(measurement_indices)} measurements. "
                        "Inspect broad gates, duplicates, and birth uncertainty."
                    )

        # Capture after track prediction and before JPDA mutates any bank.
        self.predicted_diagnostics = {
            "banks": [diagnostic_bank_snapshot(bank) for bank in banks],
            "gating_distances": diagnostic_distances(distances),
            "validation": np.asarray(validation, dtype=bool).tolist(),
        }
        return distances, validation


def write_detection_log(writer, frame, radar, birth_positions, birth_allowed):
    """Serialize the exact ordered measurements supplied to tracker.step()."""
    if len(radar) != len(birth_positions):
        raise ValueError("Radar and birth-position counts disagree")
    if birth_allowed is not None and len(birth_allowed) != len(radar):
        raise ValueError("Birth-motion mask length disagrees")
    for j, (native, position) in enumerate(zip(radar, birth_positions)):
        z = np.asarray(native.value, dtype=float)
        xy = np.asarray(position.value, dtype=float)
        writer.writerow({
            "frame": frame.frame,
            "timestamp_s": frame.timestamp,
            "measurement_index": j,
            "range_m": float(z[0]),
            "bearing_rad": float(z[1]),
            "range_rate_mps": float(z[2]),
            "covariance_json": json.dumps(np.asarray(native.covariance).tolist()),
            "world_x_m": float(xy[0]),
            "world_y_m": float(xy[1]),
            "world_covariance_json": json.dumps(np.asarray(position.covariance).tolist()),
            "motion_birth_allowed": (
                True if birth_allowed is None else bool(birth_allowed[j])
            ),
        })


def write_association_log(writer, frame, result):
    """Beta column zero is null; real detection j uses beta column j+1."""
    for i, track_id in enumerate(result.row_track_ids):
        for column, probability in enumerate(result.beta[i]):
            j = column - 1
            writer.writerow({
                "frame": frame.frame,
                "timestamp_s": frame.timestamp,
                "assignment_row": i,
                "track_id": track_id,
                "measurement_index": j,
                "is_null": column == 0,
                "validated": "" if column == 0 else bool(result.validation[i, j]),
                "association_probability": float(probability),
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("results/moving_jpda"))
    parser.add_argument("--filter", choices=("ekf", "ukf"), default="ekf")
    parser.add_argument("--pd", type=float, default=0.9)
    parser.add_argument("--kappa", type=float, default=0.01)
    parser.add_argument("--deletion-misses", type=int, default=20)
    parser.add_argument("--max-event-bound", type=int, default=100000)
    parser.add_argument(
        "--cluster-distance",
        type=float,
        default=2.5,
    )
    parser.add_argument(
        "--birth-motion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require ego-motion-compensated radial motion evidence for track births.",
    )
    parser.add_argument(
        "--reflection-position-std", type=float, default=0.0,
        help="Additional planar reflection-offset standard deviation in metres; 0 preserves baseline",
    )
    parser.add_argument("--birth-min-radial-speed", type=float, default=0.5)
    parser.add_argument("--birth-motion-sigma", type=float, default=2.0)
    parser.add_argument(
        "--drop-start",
        type=float,
        default=None,
        help="Start of simulated detection dropout, seconds from first radar scan",
    )
    parser.add_argument(
        "--drop-duration",
        type=float,
        default=None,
        help="Duration of simulated detection dropout in seconds",
    )
    args = parser.parse_args()
    if (args.drop_start is None) != (args.drop_duration is None):
        parser.error("Supply --drop-start and --drop-duration together")

    if args.drop_start is not None:
        if (
            not np.isfinite(args.drop_start)
            or args.drop_start < 0
            or not np.isfinite(args.drop_duration)
            or args.drop_duration <= 0
        ):
            parser.error("Dropout start must be >= 0 and duration > 0")




    if args.frames < 1 or args.max_event_bound < 1:
        parser.error("--frames and --max-event-bound must be positive")

    cfg = Config(
        cluster_distance=args.cluster_distance,
        reflection_position_std=args.reflection_position_std,
    ).validate()
    metadata, recording = load_recording(args.dataset)

    # The initializer is called synchronously within the current scan.
    current_geometry = None

    def initialize(proposal):
        bank, _ = build_estimator(
            "IMM",
            args.filter,
            proposal.belief.state.x,
            proposal.belief.state.P,
            cfg,
            geometry=current_geometry,
        )
        return bank

    tracker = JPDATracker(
        gating=ReplayGating(max_event_bound=args.max_event_bound),
        detection_probability=args.pd,
        clutter_intensity=args.kappa,
        lifecycle_policy=CountingLifecycle(
            LifecycleConfig(
                confirmation_hits=3,
                confirmation_opportunities=5,
                hit_probability_threshold=0.7,
                deletion_misses=args.deletion_misses,
            )
        ),
        birth_pool=HistoryCandidatePool(
            max_age=1.0,
            max_gap=0.25,
            min_observations=4,
            min_span=0.25,
            max_speed=40.0,
            minimum_speed=0.5,
            acceleration_covariance=np.eye(2),
            position_margin=1.0,
            fit_probability=0.99,
        ),
        birth_initializer=initialize,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output / stamp
    output.mkdir(parents=True)

    configuration = {        "preprocessing": {
            "cluster_distance_m": cfg.cluster_distance,
            "cluster_rate_distance_mps": cfg.cluster_rate_distance,
            "min_points": cfg.min_points,
            "reflection_position_std_m": cfg.reflection_position_std,
            "reflection_model": "Isotropic position-offset covariance approximation; Doppler variance unchanged; not a temporal extent model",
            "dropout_semantics": (
            "All detections removed during [start, end); "
            "eligible opportunities remain; geometry and prediction continue"
        ),
        },
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "metadata_schema": metadata["schema"],
        "ego_geometry": "ideal recorded simulator geometry; planar approximation",
        "target_truth_used": False,
        "diagnostic_logging": {
            "detections": "Exact ordered tracker inputs after optional dropout; native bearing and rate follow measurement-model conventions",
            "associations": "JPDA marginals; measurement_index=-1 denotes null; indices are local to each scan",
            "raw_radar": "Original dataset points.csv, unchanged",
            "imm_diagnostics": "Predicted banks captured in gating after prediction, before update; post-step includes surviving tracks and new births; gating distance units follow Gating.validate",
            "birth_mask": "Motion eligibility only; not a birth decision or update mask",
        },
        "track_reference": "radar cluster representative, not actor centre",
        "birth": "history-based weighted position/velocity initialization",
        "birth_confirmation": "proposal initialization counts as first lifecycle hit",
        "kappa_units": "expected clutter count per m * rad * (m/s)",
        "calibration": "PD, clutter intensity and cluster R are provisional",
    }
    (output / "config.json").write_text(
        json.dumps(configuration, indent=2) + "\n"
    )

    fields = [
        "frame", "timestamp_s", "track_id", "status", "published",
        "x_m", "y_m", "vx_mps", "vy_mps",
        "association_support", "support_age_s", "consecutive_misses",
    ]
    scan_fields = [
        "frame", "timestamp_s", "candidates", "active", "published",
        "births", "deletions", "pending_seeds", "detection_dropout", "tracker_detections",
    ]
    detection_fields = [
        "frame", "timestamp_s", "measurement_index", "range_m", "bearing_rad",
        "range_rate_mps", "covariance_json", "world_x_m", "world_y_m",
        "world_covariance_json", "motion_birth_allowed",
    ]
    association_fields = [
        "frame", "timestamp_s", "assignment_row", "track_id",
        "measurement_index", "is_null", "validated", "association_probability",
    ]
    totals = Counter()

    print("Loaded:", len(recording), "scans", flush=True)
    print("Output:", output, flush=True)

    with (
        (output / "tracks.csv").open("w", newline="") as tracks_file,
        (output / "scans.csv").open("w", newline="") as scans_file,
        (output / "detections.csv").open("w", newline="") as detections_file,
        (output / "associations.csv").open("w", newline="") as associations_file,
        (output / "imm_diagnostics.jsonl").open("w") as diagnostics_file,
    ):
        writer = csv.DictWriter(tracks_file, fieldnames=fields)
        scan_writer = csv.DictWriter(scans_file, fieldnames=scan_fields)
        writer.writeheader()
        scan_writer.writeheader()
        detection_writer = csv.DictWriter(detections_file, fieldnames=detection_fields)
        association_writer = csv.DictWriter(associations_file, fieldnames=association_fields)
        detection_writer.writeheader()
        association_writer.writeheader()

        for index, (frame, geometry) in enumerate(
            recording[:args.frames], start=1
        ):
            current_geometry = geometry

            candidates, radar, birth_positions = build_moving_detections(
                frame, geometry, cfg
            )
            elapsed = frame.timestamp - recording[0][0].timestamp
            dropped = False

            if args.drop_start is not None:
                # Recorded timestamps have small floating-point offsets.
                relative = round(elapsed, 6)
                dropped = (
                    args.drop_start
                    <= relative
                    < args.drop_start + args.drop_duration
                )

            generated_detection_count = len(radar)

            if dropped:
                radar = []
                birth_positions = []


            for track in tracker.tracks:
                for adapter in track.estimator.filters:
                    adapter.filter.measurement_model.set_geometry(geometry)

            birth_allowed = None

            if args.birth_motion:
                birth_allowed, _, _ = birth_motion_evidence(
                    radar,
                    geometry,
                    minimum_radial_speed=args.birth_min_radial_speed,
                    sigma_multiplier=args.birth_motion_sigma,
                )

            write_detection_log(
                detection_writer, frame, radar, birth_positions, birth_allowed
            )

            tracker.gating.predicted_diagnostics = None
            result = tracker.step(
                radar,
                timestamp=frame.timestamp,
                birth_measurements=birth_positions,
                birth_allowed=birth_allowed,
            )

            write_association_log(association_writer, frame, result)

            diagnostic_record = {
                "frame": frame.frame,
                "timestamp_s": frame.timestamp,
                "row_track_ids": list(result.row_track_ids),
                "predicted": tracker.gating.predicted_diagnostics,
                "beta": np.asarray(result.beta).tolist(),
                "deleted_ids": list(result.deleted_ids),
                "born_ids": list(result.born_ids),
                "post_step": [
                    {"track_id": track.id,
                     "status": track.lifecycle.status.name,
                     "belief": diagnostic_bank_snapshot(track.estimator)}
                    for track in tracker.tracks
                ],
            }
            diagnostics_file.write(json.dumps(diagnostic_record, allow_nan=False) + "\n")

            published = {item.id for item in result.outputs}

            for track in tracker.tracks:
                state = track.estimator.state_snapshot()
                writer.writerow({
                    "frame": frame.frame,
                    "timestamp_s": frame.timestamp,
                    "track_id": track.id,
                    "status": track.lifecycle.status.name,
                    "published": track.id in published,
                    "x_m": state.x[0],
                    "y_m": state.x[1],
                    "vx_mps": state.x[2],
                    "vy_mps": state.x[3],
                    "association_support": track.lifecycle.association_support,
                    "support_age_s": track.support_age(tracker.policy),
                    "consecutive_misses": track.lifecycle.consecutive_misses,
                })

            scan_writer.writerow({
                "frame": frame.frame,
                "timestamp_s": frame.timestamp,
                "candidates": len(candidates),
                "active": len(tracker.tracks),
                "published": len(result.outputs),
                "births": len(result.born_ids),
                "deletions": len(result.deleted_ids),
                "pending_seeds": tracker.birth_pool.pending_count,
                "detection_dropout": dropped,
                "tracker_detections": len(radar),
            })

            totals["scans"] += 1
            totals["births"] += len(result.born_ids)
            totals["deletions"] += len(result.deleted_ids)
            totals["published_track_scans"] += len(result.outputs)
            totals["dropout_scans"] += int(dropped)
            totals["suppressed_detections"] += (
                generated_detection_count if dropped else 0
            )

            if index % 20 == 0:
                print(
                    f"{index}: candidates={len(candidates)}, "
                    f"active={len(tracker.tracks)}, "
                    f"published={len(result.outputs)}, "
                    f"births={len(result.born_ids)}",
                    flush=True,
                )
                tracks_file.flush()
                scans_file.flush()
                detections_file.flush()
                associations_file.flush()
                diagnostics_file.flush()

    (output / "summary.json").write_text(
        json.dumps(dict(totals), indent=2) + "\n"
    )
    print(json.dumps(dict(totals), indent=2))
    print("Saved:", output)


if __name__ == "__main__":
    main()