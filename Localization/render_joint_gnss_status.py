"""Score paired CARLA radar runs and animate traffic on two LiDAR maps."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from scipy.optimize import linear_sum_assignment


def rows(path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle)


def grouped(path):
    data = defaultdict(list)
    for row in rows(path):
        data[int(row["frame"])].append(row)
    return data


def xy(rows, flip_y=False):
    sign = -1 if flip_y else 1
    return np.array([(float(r["x_m"]), sign * float(r["y_m"])) for r in rows],
                    dtype=float).reshape(-1, 2)


def tracks(path):
    data = {}
    for frame, records in grouped(path / "tracks.csv").items():
        data[frame] = [r for r in records if r["published"].lower() in ("true", "1")]
    return data


def get_eligible(records, radar, max_range, half_fov):
    xyz = np.array([[float(r[key]) for key in ("x_m", "y_m", "z_m")]
                    for r in records], dtype=float).reshape(-1, 3)
    origin = [float(radar[key]) for key in ("radar_x_m", "radar_y_m", "radar_z_m")]
    delta = xyz - origin
    angle = np.arctan2(delta[:, 1], delta[:, 0]) - np.deg2rad(float(radar["radar_yaw_deg"]))
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    return (np.linalg.norm(delta, axis=1) <= max_range) & (np.abs(angle) <= half_fov)


def match(track_xy, truth_xy, gate):
    delta = track_xy[:, None, :] - truth_xy[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    # Prioritize number of in-gate matches, then distance.
    penalty = (min(distance.shape) + 1) * gate
    i, j = linear_sum_assignment(np.where(distance <= gate, distance, penalty))
    accepted = distance[i, j] <= gate
    return i[accepted], j[accepted], distance[i[accepted], j[accepted]]


def summary(errors, counts, switches):
    values = np.concatenate(errors)
    matched, missed, extra = np.sum(counts, axis=0).tolist()
    return dict(matches=matched, missed_eligible=missed, unmatched_published=extra,
                published_match_rate=matched / (matched + extra) if matched + extra else None,
                geometric_coverage=matched / (matched + missed) if matched + missed else None,
                matched_rmse_m=float(np.sqrt(np.mean(values**2))) if len(values) else None,
                matched_p95_m=float(np.percentile(values, 95)) if len(values) else None,
                id_switches_consecutive_matched_scans=switches)


def score(args):
    base_scans = list(rows(args.control / "scans.csv"))
    fused_scans = list(rows(args.fused / "scans.csv"))
    frames = [int(r["frame"]) for r in base_scans]
    if (len(frames) != 8890 or len(set(frames)) != len(frames)
            or frames != [int(r["frame"]) for r in fused_scans]):
        raise ValueError("Expected the same 8,890 scan frames in both runs.")
    status_path = args.mapping / "gnss_status.csv"
    if status_path.is_file():
        statuses = {int(r["frame"]): r for r in rows(status_path)}
        for scan in base_scans:
            frame = int(scan["frame"])
            if frame not in statuses or abs(float(statuses[frame]["timestamp_s"])
                                            - float(scan["timestamp_s"])) > 1e-5:
                raise ValueError(f"GNSS status missing or misaligned at scan {frame}")
        args.gnss_status = statuses

    timestamps = np.array([float(r["timestamp_s"]) for r in base_scans])
    if np.any(np.diff(timestamps) <= 0) or not np.allclose(
        timestamps, [float(r["timestamp_s"]) for r in fused_scans], rtol=0, atol=1e-8
    ):
        raise ValueError("Paired scan times differ or are out of order.")
    motion = {int(r["frame"]): r for r in rows(args.mapping / "ego_pose_and_error.csv")}
    radar = {int(r["frame"]): r for r in rows(args.radar_poses)}
    wanted = set(frames)
    traffic = defaultdict(list)
    for r in rows(args.capture / "traffic_ground_truth.csv"):
        frame = int(r["frame"])
        if frame in wanted:
            traffic[frame].append(r)
    if any(len(traffic[f]) != 24 for f in frames):
        raise ValueError("Traffic truth is incomplete for the paired scans.")
    track_lists = [tracks(args.control), tracks(args.fused)]
    meta = json.loads((args.capture / "metadata.json").read_text())
    radar_meta = meta["sensor_attributes"]["radar"]
    max_range = float(radar_meta["range"])
    half_fov = np.deg2rad(float(radar_meta["horizontal_fov"]) / 2)

    error_lists = [[], []]
    counts = [[], []]
    switches = [0, 0]
    previous = [{}, {}]
    display, csv_rows = [], []
    for n, (frame, timestamp) in enumerate(zip(frames, timestamps)):
        pose = motion[frame]
        if any(abs(float(r["timestamp_s"]) - timestamp) > 1e-5
               for r in (radar[frame], pose, *traffic[frame])):
            raise ValueError(f"Timestamp mismatch at frame {frame}")
        truth = traffic[frame]
        positions = xy(truth)
        mask = get_eligible(truth, radar[frame], max_range, half_fov)
        eligible_ids = np.asarray([int(r["actor_id"]) for r in truth])[mask]
        eligible_xy = positions[mask]
        scan_rmse = []
        for branch, scans in enumerate((base_scans, fused_scans)):
            records = track_lists[branch].get(frame, [])
            if len(records) != int(scans[n]["published"]):
                raise ValueError(f"Published count disagrees at frame {frame}")
            # The track logs use the reflected world-y convention.
            track_xy = xy(records, flip_y=True)
            i, j, distance = match(track_xy, eligible_xy, args.gate)
            current = {int(eligible_ids[k]): records[h]["track_id"] for h, k in zip(i, j)}
            switches[branch] += sum(actor in previous[branch] and previous[branch][actor] != tid
                                    for actor, tid in current.items())
            previous[branch] = current
            error_lists[branch].append(distance)
            counts[branch].append((len(i), len(eligible_xy) - len(i), len(records) - len(i)))
            scan_rmse.append(float(np.sqrt(np.mean(distance**2))) if len(distance) else np.nan)
            if branch == 1:
                estimated_xy = track_xy
                track_ids = [r["track_id"] for r in records]
        ego_error = float(pose["horizontal_error_m"])
        display.append((positions, mask, estimated_xy, track_ids,
                        [float(pose[k]) for k in ("truth_east_m", "truth_north_m")],
                        [float(pose[k]) for k in ("east_m", "north_m")]))
        csv_rows.append((frame, timestamp - timestamps[0], ego_error, *scan_rmse,
                         *counts[0][-1], *counts[1][-1]))
    table = np.asarray(csv_rows)
    metrics = dict(scans=len(frames), gate_m=args.gate,
                   ego_position_rmse_m=float(np.sqrt(np.mean(table[:, 2]**2))),
                   radar_with_truth_ego=summary(error_lists[0], counts[0], switches[0]),
                   radar_with_estimated_ego=summary(error_lists[1], counts[1], switches[1]))
    return table, display, metrics


def lidar_layers(args, first_frame, last_frame, low, high, cell):
    """Yield estimated-map cells from matched LiDAR packets in timestamp order."""
    poses = {int(r["frame"]): r for r in rows(args.mapping / "ego_pose_and_error.csv")}
    meta = json.loads((args.capture / "metadata.json").read_text())
    mount = np.asarray(meta["sensor_to_body_matrices"]["lidar"]).reshape(4, 4)
    packets = [r for r in rows(args.capture / "lidar_index.csv")
               if int(r["frame"]) in poses]
    packets = [r for r in packets[::args.packet_stride]
               if first_frame <= int(r["frame"]) <= last_frame]
    if not packets or any(int(a["frame"]) >= int(b["frame"])
                          for a, b in zip(packets, packets[1:])):
        raise ValueError("LiDAR packets are missing or out of order.")
    shape = high - low
    with (args.capture / "lidar.xyzi").open("rb") as handle:
        for packet in packets:
            frame = int(packet["frame"])
            est = poses[frame]
            t = float(packet["timestamp_s"])
            if abs(t - float(est["timestamp_s"])) > 1e-5:
                raise ValueError(f"LiDAR pose timestamp mismatch at {frame}")
            size = 16 * int(packet["point_count"])
            handle.seek(int(packet["byte_offset"]))
            raw = handle.read(size)
            if len(raw) != size:
                raise ValueError(f"Incomplete LiDAR packet at {frame}")
            points = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)[::args.point_stride, :3]
            points = points[np.isfinite(points).all(axis=1)]
            body = (points @ mount[:3, :3].T + mount[:3, 3])[:, :2]
            x, y, yaw = (float(est[key]) for key in ("east_m", "north_m", "yaw_rad"))
            c, s = np.cos(yaw), np.sin(yaw)
            world = body @ np.array([[c, s], [-s, c]]) + [x, y]
            cells = np.floor(world / cell).astype(int) - low
            valid = np.all((cells >= 0) & (cells < shape), axis=1)
            yield frame, cells[valid]


def render(args, table, display):
    with np.load(args.mapping / "lidar_map_cells.npz") as maps:
        cell = float(maps["cell_size_m"])
        reference_points = (maps["truth_cells"] + 0.5) * cell
        estimated_points = (maps["gnss_imu_cells"] + 0.5) * cell
        bounds_points = np.vstack((reference_points, estimated_points))
    lo, hi = bounds_points.min(axis=0) - 10, bounds_points.max(axis=0) + 10
    # The saved maps establish a shared viewport for the growing maps.
    cell = max(cell, float(np.max(hi - lo)) / 1800)
    low, high = np.floor(lo / cell).astype(int), np.ceil(hi / cell).astype(int)
    width, height = high - low
    extent = [low[0] * cell, high[0] * cell, low[1] * cell, high[1] * cell]
    raster = np.zeros((height, width), dtype=np.uint8)
    packets = lidar_layers(args, int(table[0, 0]), int(table[-1, 0]), low, high, cell)
    pending = next(packets, None)
    fig = plt.figure(figsize=(14, 9), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(2.4, 1))
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharex=left, sharey=left)
    error = fig.add_subplot(grid[1, :])
    left.scatter(*reference_points.T, s=0.4, c="#c5cbd0", linewidths=0)
    estimated_image = right.imshow(raster, origin="lower", extent=extent,
                                    interpolation="nearest", cmap="Greys", vmin=0, vmax=2)
    moving, egos = [], []
    for ax, title, label, color in (
        (left, "CARLA ego pose · completed LiDAR reference", "Traffic truth", "#346ca0"),
        (right, "Fused ego pose · growing LiDAR map", "Published radar tracks", "#a64c24"),
    ):
        moving.append(ax.scatter([], [], s=32, color=color, label=label, zorder=3))
        egos.append(ax.scatter([], [], s=56, c="#087d65", marker="^", label="Ego", zorder=4))
        ax.set(title=title, xlabel="East (m)", ylabel="North (m)", aspect="equal")
        ax.legend(loc="upper right", fontsize=8)
    left.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
    left_extra = left.scatter([], [], s=16, color="#77818a", alpha=0.65, zorder=2)
    times = table[:, 1]
    lines = [error.plot([], [], color=color, label=label, **style)[0]
             for color, label, style in (
        ("#087d65", "Localization · ego position error", {"lw": 1}),
        ("#346ca0", "Perception · matched RMSE with true ego", {"marker": ".", "ms": 2, "ls": "none"}),
        ("#a64c24", "Combined · matched RMSE with fused ego", {"marker": ".", "ms": 2, "ls": "none"}),
    )]
    cursor = error.axvline(0, color="#404a54", lw=0.8)
    error.set(xlim=(0, times[-1]), ylim=(0, 1.08 * np.nanmax(table[:, 2:5])),
              xlabel="Elapsed time (s)", ylabel="Horizontal error (m)")
    error.grid(alpha=0.2)
    error.legend(loc="upper right", fontsize=8)
    title = fig.suptitle("")
    labels = []
    frame_count = int(np.floor(times[-1] * args.fps)) + 1
    writer = FFMpegWriter(fps=args.fps, codec="libx264",
                          extra_args=["-preset", "fast", "-pix_fmt", "yuv420p"])
    video = args.output / "joint_localization_perception.mp4"
    with writer.saving(fig, str(video), dpi=100):
        for k in range(frame_count):
            t = times[-1] if k == frame_count - 1 else k / args.fps
            i = np.searchsorted(times, t + 1e-8, side="right") - 1
            changed = False
            while pending is not None and pending[0] <= int(table[i, 0]):
                x, y = pending[1].T
                raster[y, x] = 1
                pending = next(packets, None)
                changed = True
            if changed:
                estimated_image.set_data(raster)
            traffic, mask, estimated, ids, ego_true, ego_est = display[i]
            moving[0].set_offsets(traffic[mask])
            left_extra.set_offsets(traffic[~mask])
            moving[1].set_offsets(estimated)
            for handle, pos in zip(egos, (ego_true, ego_est)):
                handle.set_offsets([pos])
            for label in labels:
                label.remove()
            labels.clear()
            for (x, y), tid in zip(estimated, ids):
                if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
                    labels.append(right.annotate(str(tid), (x, y), xytext=(4, 4),
                                  textcoords="offset points", fontsize=7, clip_on=True))
            for j, line in enumerate(lines, 2):
                line.set_data(times[:i+1], table[:i+1, j])
            cursor.set_xdata([times[i], times[i]])
            matched, missed, extra = map(int, table[i, 8:11])
            title.set_text(f"{times[i]:06.2f} s   ·   CARLA scan {int(table[i, 0])}"
                           f"   ·   Fused radar: {matched} matched / {missed} missed / {extra} unmatched")
            if args.gnss_status is not None:
                status = args.gnss_status[int(table[i, 0])]
                message = status["status"]
                if status["accepted"] == "0":
                    message += " · fix rejected"
                title.set_text(title.get_text() + "\n" + message)
            writer.grab_frame()
            if (k + 1) % 200 == 0 or k + 1 == frame_count:
                print(f"Rendered {k+1:,}/{frame_count:,} video frames", flush=True)
    plt.close(fig)
    print(f"Saved {video}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "mapping", "radar_poses", "control", "fused", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--gate", type=float, default=4)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--packet-stride", type=int, default=5)
    parser.add_argument("--point-stride", type=int, default=4)
    args = parser.parse_args()
    if not np.isfinite(args.gate) or args.gate <= 0 or args.fps < 1:
        parser.error("The match radius and playback FPS must be positive.")
    if min(args.packet_stride, args.point_stride) < 1:
        parser.error("LiDAR strides must be positive.")
    if not args.no_video and not FFMpegWriter.isAvailable():
        parser.error("FFmpeg is required for video encoding.")
    args.gnss_status = None
    table, display, metrics = score(args)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savetxt(args.output / "errors_by_scan.csv", table, delimiter=",",
               fmt=["%d", "%.6f", "%.8f", "%.8f", "%.8f", *["%d"] * 6],
               header="frame,elapsed_s,ego_error_m,perception_rmse_m,combined_rmse_m,"
                      "control_matched,control_missed,control_unmatched,"
                      "fused_matched,fused_missed,fused_unmatched", comments="")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    if not args.no_video:
        render(args, table, display)


if __name__ == "__main__":
    main()
