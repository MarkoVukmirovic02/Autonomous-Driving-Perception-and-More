
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from bisect import bisect_right
from collections import defaultdict
import gzip

def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, header, rows):
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=600)
    args = parser.parse_args()

    capture = args.capture
    frames = read_rows(capture / "radar_frames.csv")[:args.frames]
    if args.frames < 1 or len(frames) != args.frames:
        raise ValueError("Requested frame count is outside the capture")

    truth = read_rows(capture / "ground_truth.csv")
    truth_index = {int(row["frame"]): i for i, row in enumerate(truth)}
    times = np.array([float(row["timestamp_s"]) for row in truth])
    yaw = np.unwrap(np.deg2rad([float(row["yaw_deg"]) for row in truth]))
    if np.any(np.diff(times) <= 0):
        raise ValueError("Ground-truth timestamps must increase")

    # The new capture has pose samples at 100 Hz but no actor angular-rate log.
    yaw_rate_degps = np.rad2deg(np.gradient(yaw, times))

    metadata = json.loads((capture / "metadata.json").read_text())
    mount = np.asarray(metadata["sensor_to_body_matrices"]["radar"]).reshape(4, 4)
    mount_x, mount_y, mount_z = mount[:3, 3]
    mount_yaw_deg = np.rad2deg(np.arctan2(mount[1, 0], mount[0, 0]))

    # Exclude the 15 invalid returns observed in this capture's startup scan.
    empty_frame = 340823
    selected = {int(row["frame"]): row for row in frames}
    groups = {frame_id: [] for frame_id in selected}

    with (capture / "radar_points.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            frame_id = int(row["frame"])
            if frame_id in groups:
                groups[frame_id].append(row)

    frame_rows, pose_rows, motion_rows = [], [], []
    points = []
    for scan in frames:
        frame_id = int(scan["frame"])
        timestamp = float(scan["timestamp_s"])
        index = truth_index[frame_id]
        ego = truth[index]
        if abs(times[index] - timestamp) > 1e-8:
            raise ValueError(f"Ego and radar timestamps differ at frame {frame_id}")

        returns = groups[frame_id]
        if len(returns) != int(scan["point_count"]):
            raise ValueError(f"Raw point count mismatch at frame {frame_id}")
        if frame_id == empty_frame:
            returns = []

        x, y, z = (float(ego[f"{axis}_m"]) for axis in ("x", "y", "z"))
        c, s = np.cos(yaw[index]), np.sin(yaw[index])
        radar_x = x + c * mount_x - s * mount_y
        radar_y = y + s * mount_x + c * mount_y
        stamp = (frame_id, scan["timestamp_s"])

        frame_rows.append((*stamp, len(returns)))
        pose_rows.append((
            *stamp, x, y, z,
            radar_x, radar_y, z + mount_z,
            float(ego["yaw_deg"]) + mount_yaw_deg,
        ))
        motion_rows.append((
            *stamp, ego["vx_mps"], ego["vy_mps"], yaw_rate_degps[index],
        ))
        points.extend((
            row["frame"], row["timestamp_s"], row["range_m"],
            row["azimuth_rad"], row["elevation_rad"],
            row["raw_radial_velocity_mps"],
        ) for row in returns)

    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / "frames.csv",
               ("frame", "timestamp_s", "point_count"), frame_rows)
    write_rows(args.output / "sensor_poses.csv", (
        "frame", "timestamp_s", "ego_x_m", "ego_y_m", "ego_z_m",
        "radar_x_m", "radar_y_m", "radar_z_m", "radar_yaw_deg",
    ), pose_rows)
    write_rows(args.output / "ego_kinematics.csv", (
        "frame", "timestamp_s", "ego_vx_mps", "ego_vy_mps", "ego_wz_degps",
    ), motion_rows)
    write_rows(args.output / "points.csv", (
        "frame", "timestamp_s", "range_m", "azimuth_rad",
        "elevation_rad", "radial_velocity_mps",
    ), points)

    metadata.update(
        status="complete",
        schema="carla_moving_ego_long_v3",
        recorded_frames=len(frame_rows),
        recorded_points=len(points),
        source_capture=str(capture),
        empty_startup_frame=empty_frame,
    )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Adapted {len(frame_rows):,} scans and {len(points):,} returns")

    camera_rows = sorted(
        read_rows(capture / "camera_index.csv"),
        key=lambda row: float(row["timestamp_s"]),
    )
    camera_times = [float(row["timestamp_s"]) for row in camera_rows]

    returns_by_frame = defaultdict(list)
    for frame, _, range_m, azimuth, elevation, radial_velocity in points:
        returns_by_frame[int(frame)].append([
            float(range_m), float(azimuth), float(elevation),
            float(radial_velocity),
        ])

    replay_path = args.output / "radar_replay_frames.jsonl.gz"
    with gzip.open(replay_path, "wt", encoding="utf-8") as file:
        for scan, pose in zip(frame_rows, pose_rows):
            frame_id, timestamp, _ = scan
            timestamp_s = float(timestamp)
            camera_index = bisect_right(camera_times, timestamp_s) - 1
            camera = camera_rows[camera_index] if camera_index >= 0 else None

            record = {
                "frame": frame_id,
                "timestamp_s": timestamp_s,
                "ego_xyz_m": list(pose[2:5]),
                "radar_xyz_m": list(pose[5:8]),
                "radar_yaw_deg": float(pose[8]),
                "camera": None if camera is None else {
                    "frame": int(camera["frame"]),
                    "timestamp_s": float(camera["timestamp_s"]),
                    "path": camera["path"],
                },
                "returns": returns_by_frame.get(frame_id, []),
            }
            file.write(json.dumps(record, separators=(",", ":")) + "\n")

    print(f"Saved {len(frame_rows):,} replay frames to {replay_path}")



if __name__ == "__main__":
    main()
