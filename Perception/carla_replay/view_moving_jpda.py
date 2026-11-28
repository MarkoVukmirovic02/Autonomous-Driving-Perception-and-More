"""Inspect saved moving-radar JPDA output.

Ground truth is displayed for evaluation only.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np

from .moving_jpda import load_recording
from .moving_detections import build_moving_detections
from .pipeline import Config, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--range", type=float, default=120.0)
    args = parser.parse_args()

    if args.range <= 0:
        parser.error("--range must be positive")

    _, recording = load_recording(args.dataset)
    scans = read_csv(args.results / "scans.csv")
    tracks = read_csv(args.results / "tracks.csv")

    if not scans:
        raise ValueError("No replay scan records")

    recording_by_frame = {
        frame.frame: (frame, geometry)
        for frame, geometry in recording
    }
    frame_ids = [int(row["frame"]) for row in scans]
    wanted = set(frame_ids)

    track_groups = {frame: [] for frame in frame_ids}
    for row in tracks:
        frame = int(row["frame"])
        if frame in wanted:
            track_groups[frame].append(row)

    truth_groups = {frame: [] for frame in frame_ids}
    truth_path = args.dataset / "traffic_ground_truth.csv"

    if truth_path.exists():
        with truth_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                frame = int(row["frame"])
                if frame in wanted:
                    truth_groups[frame].append(row)

    configuration = json.loads(
        (args.results / "config.json").read_text()
    )

    preprocessing = configuration.get("preprocessing", {})

    cfg = Config(
        cluster_distance=preprocessing.get(
            "cluster_distance_m", 2.5
        ),
        cluster_rate_distance=preprocessing.get(
            "cluster_rate_distance_mps", 0.6
        ),
        min_points=preprocessing.get("min_points", 2),
    ).validate()    # Must match preprocessing used by the replay.
    # Current replay uses Config() defaults.

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.subplots_adjust(bottom=0.17)

    slider_ax = fig.add_axes([0.15, 0.06, 0.7, 0.035])
    slider = Slider(
        slider_ax,
        "Scan",
        0,
        max(1, len(frame_ids) - 1),
        valinit=0,
        valstep=1,
    )

    cluster_cache = {}
    state = {"playing": False}

    def local_positions(geometry, positions):
        if not positions:
            return np.empty((0, 2))
        return np.array([
            geometry.world_to_sensor_position(position)
            for position in positions
        ])

    def visible(position):
        forward, left = position
        return (
            0 <= forward <= args.range
            and abs(left) <= args.range / 2
        )

    def draw(index):
        index = min(int(index), len(frame_ids) - 1)
        frame_id = frame_ids[index]
        frame, geometry = recording_by_frame[frame_id]
        scan = scans[index]

        if frame_id not in cluster_cache:
            candidates, _, _ = build_moving_detections(
                frame, geometry, cfg
            )
            cluster_cache[frame_id] = candidates

        ax.clear()

        # Nominal horizontal field of view: +/-45 degrees.
        distance = np.linspace(0, args.range, 100)
        ax.plot(distance, distance, ":", color="0.8")
        ax.plot(distance, -distance, ":", color="0.8")

        candidates = cluster_cache[frame_id]
        if candidates:
            xy = np.array([candidate.xy for candidate in candidates])
            ax.scatter(
                xy[:, 0], xy[:, 1],
                marker="x", color="0.45", s=35,
                label="Radar clusters",
            )

        # Actor origins are reference markers, not radar centroids.
        truth_rows = truth_groups[frame_id]
        truth_positions = local_positions(
            geometry,
            [
                np.array([
                    float(row["actor_x_m"]),
                    -float(row["actor_y_m"]),
                ])
                for row in truth_rows
            ],
        )

        truth_label_used = False
        for row, position in zip(truth_rows, truth_positions):
            if not visible(position):
                continue

            ax.scatter(
                position[0], position[1],
                marker="s", facecolors="none",
                edgecolors="green", s=100,
                label=(
                    "Truth actor origin"
                    if not truth_label_used else None
                ),
            )
            truth_label_used = True
            ax.annotate(
                f"A{row['actor_id']}",
                position,
                xytext=(4, -12),
                textcoords="offset points",
                color="green",
                fontsize=8,
            )

        used_labels = set()

        for row in track_groups[frame_id]:
            position = geometry.world_to_sensor_position(
                np.array([float(row["x_m"]), float(row["y_m"])])
            )
            if not visible(position):
                continue

            published = str(row["published"]).lower() == "true"
            supported = float(row["association_support"]) >= 0.7

            if not published:
                label, color, marker = "Tentative", "orange", "^"
            elif supported:
                label, color, marker = "Confirmed: support >= 0.7", "blue", "o"
            else:
                label, color, marker = "Confirmed: support < 0.7", "red", "o"

            ax.scatter(
                position[0], position[1],
                marker=marker,
                facecolors="none",
                edgecolors=color,
                s=90,
                label=label if label not in used_labels else None,
            )
            used_labels.add(label)

            ax.annotate(
                f"T{row['track_id']}",
                position,
                xytext=(4, 5),
                textcoords="offset points",
                color=color,
                fontsize=8,
            )

            # Absolute object velocity expressed in current sensor axes.
            velocity = geometry.rotation.T @ np.array([
                float(row["vx_mps"]),
                float(row["vy_mps"]),
            ])
            ax.quiver(
                position[0], position[1],
                velocity[0], velocity[1],
                angles="xy", scale_units="xy", scale=1,
                color=color, width=0.003,
            )

        ax.scatter(
            [0], [0], marker=">", color="black", s=100,
            label="Radar origin",
        )

        elapsed = frame.timestamp - recording_by_frame[
            frame_ids[0]
        ][0].timestamp

        ax.set_title(
            f"Frame {frame_id} | t={elapsed:.2f} s | "
            f"clusters={scan['candidates']} | "
            f"active={scan['active']} | published={scan['published']}\n"
            "Arrows: absolute velocity (1 m drawn per 1 m/s). "
            "Truth markers: actor origins; visibility is not established."
        )
        ax.set_xlabel("Forward from radar [m]")
        ax.set_ylabel("Left from radar [m]")
        ax.set_xlim(-5, args.range)
        ax.set_ylim(-args.range / 2, args.range / 2)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
        fig.canvas.draw_idle()

    def advance():
        if not state["playing"]:
            return
        index = int(slider.val) + 1
        if index >= len(frame_ids):
            state["playing"] = False
            return
        slider.set_val(index)

    timer = fig.canvas.new_timer(interval=100)
    timer.add_callback(advance)

    def keypress(event):
        index = int(slider.val)

        if event.key == "right":
            slider.set_val(min(index + 1, len(frame_ids) - 1))
        elif event.key == "left":
            slider.set_val(max(index - 1, 0))
        elif event.key == " ":
            state["playing"] = not state["playing"]
        elif event.key == "home":
            slider.set_val(0)

    slider.on_changed(draw)
    fig.canvas.mpl_connect("key_press_event", keypress)
    timer.start()

    draw(0)
    print("Controls: slider, left/right arrows, space to play/pause.")
    plt.show()


if __name__ == "__main__":
    main()