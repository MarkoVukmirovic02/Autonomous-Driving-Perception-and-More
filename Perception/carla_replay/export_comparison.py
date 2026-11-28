"""Export synchronized camera + radar tracking comparison."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

from .moving_jpda import load_recording
from .moving_detections import build_moving_detections
from .pipeline import Config, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(
            f"{args.output} already exists; choose another output name"
        )

    _, recording = load_recording(args.dataset)
    recording = {
        frame.frame: (frame, geometry)
        for frame, geometry in recording
    }

    scans = read_csv(args.results / "scans.csv")
    scan_lookup = {int(row["frame"]): row for row in scans}
    tracks = read_csv(args.results / "tracks.csv")
    camera = read_csv(args.dataset / "camera_index.csv")

    config = json.loads((args.results / "config.json").read_text())
    preprocessing = config.get("preprocessing", {})
    cfg = Config(
        cluster_distance=preprocessing.get("cluster_distance_m", 2.5),
        cluster_rate_distance=preprocessing.get(
            "cluster_rate_distance_mps", 0.6
        ),
        min_points=preprocessing.get("min_points", 2),
    ).validate()

    track_groups = {}
    for row in tracks:
        track_groups.setdefault(int(row["frame"]), []).append(row)

    truth_groups = {}
    truth_path = args.dataset / "traffic_ground_truth.csv"
    if truth_path.exists():
        for row in read_csv(truth_path):
            truth_groups.setdefault(int(row["frame"]), []).append(row)

    # Only include camera acquisitions covered by saved tracker output.
    camera = [
        row for row in camera
        if int(row["frame"]) in scan_lookup
    ]
    if not camera:
        raise ValueError("No camera frames overlap the tracking results")

    camera_times = np.array([
        float(row["timestamp_s"]) for row in camera
    ])
    if len(camera_times) > 1 and not np.allclose(
        np.diff(camera_times), 0.1, rtol=0, atol=1e-5
    ):
        raise ValueError("Expected consecutive camera acquisitions at 10 FPS")

    for row in camera:
        frame_id = int(row["frame"])
        frame, _ = recording[frame_id]

        if abs(float(row["timestamp_s"]) - frame.timestamp) > 1e-5:
            raise ValueError("Camera/radar timestamp mismatch")
        if abs(
            float(scan_lookup[frame_id]["timestamp_s"]) - frame.timestamp
        ) > 1e-5:
            raise ValueError("Tracker/radar timestamp mismatch")
        if not (args.dataset / row["image_path"]).is_file():
            raise FileNotFoundError(row["image_path"])

    start_time = float(scans[0]["timestamp_s"])
    fig, (camera_ax, radar_ax) = plt.subplots(
        1, 2, figsize=(16, 7),
        gridspec_kw={"width_ratios": [1.25, 1]},
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(
        fps=10,
        codec="libx264",
        bitrate=4000,
        extra_args=["-pix_fmt", "yuv420p"],
    )

    with writer.saving(fig, str(args.output), dpi=100):
        for index, camera_row in enumerate(camera):
            frame_id = int(camera_row["frame"])
            frame, geometry = recording[frame_id]
            elapsed = frame.timestamp - start_time

            camera_ax.clear()
            radar_ax.clear()

            camera_ax.imshow(
                plt.imread(args.dataset / camera_row["image_path"])
            )
            camera_ax.set_title("Camera — same acquisition frame")
            camera_ax.axis("off")

            scan = scan_lookup[frame_id]
            dropped = (
                str(scan.get("detection_dropout", "False")).lower()
                == "true"
            )

            candidates, _, _ = build_moving_detections(
                frame, geometry, cfg
            )

            # Raw capture remains available, but these detections were
            # intentionally withheld from the tracker.
            if dropped:
                candidates = []
                camera_ax.text(
                    0.5, 0.05,
                    "SIMULATED RADAR DETECTION DROPOUT",
                    transform=camera_ax.transAxes,
                    ha="center",
                    color="red",
                    fontsize=11,
                    bbox=dict(facecolor="white", alpha=0.85),
                )
            if candidates:
                xy = np.array([candidate.xy for candidate in candidates])
                radar_ax.scatter(
                    xy[:, 0], xy[:, 1],
                    color="0.6", marker="x", s=25,
                    label="Radar clusters",
                )

            truth_label = True
            for row in truth_groups.get(frame_id, []):
                position = geometry.world_to_sensor_position(
                    np.array([
                        float(row["actor_x_m"]),
                        -float(row["actor_y_m"]),
                    ])
                )

                if not (
                    -5 <= position[0] <= 120
                    and abs(position[1]) <= 25
                ):
                    continue

                radar_ax.scatter(
                    *position, marker="s", s=130,
                    facecolors="none", edgecolors="green",
                    label="Truth actor origin" if truth_label else None,
                )
                truth_label = False
                radar_ax.annotate(
                    f"A{row['actor_id']}", position,
                    xytext=(4, -12), textcoords="offset points",
                    color="green", fontsize=8,
                )

            used_labels = set()
            published_count = 0

            for row in track_groups.get(frame_id, []):
                if str(row["published"]).lower() != "true":
                    continue

                published_count += 1
                position = geometry.world_to_sensor_position(
                    np.array([float(row["x_m"]), float(row["y_m"])])
                )
                velocity = geometry.rotation.T @ np.array([
                    float(row["vx_mps"]), float(row["vy_mps"])
                ])

                supported = float(row["association_support"]) >= 0.7
                color = "blue" if supported else "red"
                label = (
                    "Track: support >= 0.7"
                    if supported else "Track: support < 0.7"
                )

                radar_ax.scatter(
                    *position, marker="o", s=90,
                    facecolors="none", edgecolors=color,
                    label=label if label not in used_labels else None,
                )
                used_labels.add(label)

                speed = np.hypot(
                    float(row["vx_mps"]), float(row["vy_mps"])
                )
                radar_ax.annotate(
                    f"T{row['track_id']}  {speed:.2f} m/s",
                    position, xytext=(5, 6),
                    textcoords="offset points",
                    color=color, fontsize=9,
                )
                radar_ax.quiver(
                    *position, *velocity,
                    angles="xy", scale_units="xy", scale=1,
                    color=color, width=0.004,
                )

            radar_ax.scatter(
                [0], [0], marker=">", color="black", s=80
            )
            radar_ax.set(
                xlim=(-5, 120),
                ylim=(-25, 25),
                xlabel="Forward from radar [m]",
                ylabel="Left from radar [m]",
                title=(
                    f"IMM–JPDA | published tracks: {published_count}"
                    + (" | DETECTIONS WITHHELD" if dropped else "")
                ),
            )
            radar_ax.set_aspect("equal", adjustable="box")
            radar_ax.grid(alpha=0.25)
            radar_ax.legend(loc="upper right", fontsize=8)

            fig.suptitle(
                f"Controlled two-target stop/restart | "
                f"frame {frame_id} | t={elapsed:.2f} s",
                fontsize=14,
            )
            fig.texts[:] if False else None
            # Use a fixed footer without accumulating text objects.
            if index == 0:
                fig.text(
                    0.5, 0.02,
                    "Green: evaluation truth only. "
                    "Radar tracks represent cluster surfaces, not actor centres. "
                    "Arrows show absolute velocity.",
                    ha="center", fontsize=9,
                )

            fig.tight_layout(rect=(0, 0.05, 1, 0.94))
            writer.grab_frame()

            if (index + 1) % 50 == 0:
                print(
                    f"Encoded {index + 1}/{len(camera)} frames",
                    flush=True,
                )

    plt.close(fig)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()