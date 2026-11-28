"""Replay planar GNSS + IMU + wheel speed and compare LiDAR maps on the same CARLA scans."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np


from Localization.ego_estimator import estimate, rows




def place(points, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + [x, y]


def render_video(fig, axes, map_artists, error_artists, clouds, packet_times,
                 trajectory, cell, output, fps):
    """Accumulate the selected packets up to each video frame's timestamp."""
    ref_ax, fused_ax, error_ax = axes
    bounds = np.asarray([ref_ax.get_xlim(), ref_ax.get_ylim()])
    # Bound the video raster for long routes. The saved map keeps its 25 cm cells.
    raster_cell = max(cell, np.max(np.ptp(bounds, axis=1)) / 2000)
    low = np.floor(bounds[:, 0] / raster_cell).astype(int)
    high = np.ceil(bounds[:, 1] / raster_cell).astype(int)
    width, height = high - low
    extent = np.array([low[0], high[0], low[1], high[1]]) * raster_cell
    rasters = [np.zeros((height, width), dtype=np.uint8) for _ in range(2)]
    images = []
    locations = []
    for ax, (cloud_artist, truth_line, estimate_line), raster in zip(
        (ref_ax, fused_ax), map_artists, rasters
    ):
        cloud_artist.remove()
        for line in (truth_line, estimate_line):
            line.set_data([], [])
        images.append(ax.imshow(
            raster, origin="lower", extent=extent, interpolation="nearest",
            cmap="Greys", vmin=0, vmax=1, zorder=0,
        ))
        ax.set(xlim=bounds[0], ylim=bounds[1])
        truth_point, = ax.plot([], [], "o", ms=4, color="black")
        estimate_point, = ax.plot([], [], "o", ms=4, color="#007a91")
        locations.append((truth_point, estimate_point))

    times = trajectory[:, 1] - trajectory[0, 1]
    packet_times = np.asarray(packet_times) - trajectory[0, 1]
    errors = trajectory[:, 7]
    squared_error_sum = np.cumsum(errors**2)
    error_line, = error_artists
    error_line.set_data([], [])
    error_ax.set(xlim=(0, max(times[-1], 1 / fps)),
                 ylim=(0, max(0.1, 1.08 * errors.max())),
                 title="Horizontal ego position error against CARLA truth")
    cursor = error_ax.axvline(0, color="#687787", lw=0.9)
    error_point, = error_ax.plot([], [], "o", color="#007a91", ms=4)
    title = fig.suptitle("")
    frame_count = int(np.floor(times[-1] * fps)) + 1
    packet_index = 0
    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-preset", "fast", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(output), dpi=100):
        for frame in range(frame_count):
            time = frame / fps
            if frame == frame_count - 1:
                time = times[-1]
            end = np.searchsorted(times, time + 1e-8, side="right")
            i = end - 1
            packet_end = np.searchsorted(packet_times, time + 1e-8, side="right")
            if packet_end > packet_index:
                for cloud, raster, image in zip(clouds, rasters, images):
                    cells = np.floor(
                        np.vstack(cloud[packet_index:packet_end]) / raster_cell
                    ).astype(int) - low
                    ix, iy = cells.T
                    valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
                    raster[iy[valid], ix[valid]] = 1
                    image.set_data(raster)
                packet_index = packet_end
            for (_, truth_line, estimate_line), (truth_point, estimate_point) in zip(
                map_artists, locations
            ):
                truth_line.set_data(*trajectory[:end, 5:7].T)
                estimate_line.set_data(*trajectory[:end, 2:4].T)
                truth_point.set_data([trajectory[i, 5]], [trajectory[i, 6]])
                estimate_point.set_data([trajectory[i, 2]], [trajectory[i, 3]])
            error_line.set_data(times[:end], errors[:end])
            cursor.set_xdata([times[i], times[i]])
            error_point.set_data([times[i]], [errors[i]])
            running_rmse = np.sqrt(squared_error_sum[i] / end)
            title.set_text(f"{times[i]:6.2f} s   |   CARLA frame {int(trajectory[i, 0])}"
                           f"   |   Position error {errors[i]:.2f} m"
                           f"   |   Running RMSE {running_rmse:.2f} m")
            writer.grab_frame()
            if (frame + 1) % 200 == 0 or frame + 1 == frame_count:
                print(f"Rendered {frame + 1:,}/{frame_count:,} video frames", flush=True)


def evaluate(capture, output, meta, poses, packet_stride, point_stride, video_fps=None):
    truth = {int(r["frame"]): r for r in rows(capture / "ground_truth.csv")}
    records = []
    velocity_errors = []
    for frame, pose in sorted(poses.items()):
        t, east, north, yaw = pose[:4]
        ref = truth[frame]
        if abs(t - float(ref["timestamp_s"])) > 1e-5:
            raise ValueError(f"Truth timestamp mismatch at frame {frame}")
        x, y = float(ref["x_m"]), float(ref["y_m"])
        truth_yaw = np.deg2rad(float(ref["yaw_deg"]))
        velocity = np.array(pose[4:6])
        true_velocity = np.array([float(ref["vx_mps"]), float(ref["vy_mps"])])
        velocity_errors.append(np.linalg.norm(velocity - true_velocity))
        delta_yaw = np.arctan2(np.sin(yaw - truth_yaw), np.cos(yaw - truth_yaw))
        records.append((frame, t, east, north, yaw, x, y,
                        np.hypot(east - x, north - y), np.rad2deg(delta_yaw)))
    a = np.asarray(records)
    with (output / "ego_pose_and_error.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", "timestamp_s", "east_m", "north_m", "yaw_rad",
                         "truth_east_m", "truth_north_m", "horizontal_error_m", "yaw_error_deg"))
        writer.writerows(records)
    packets = [p for p in rows(capture / "lidar_index.csv") if int(p["frame"]) in poses]
    mount = np.asarray(meta["sensor_to_body_matrices"]["lidar"]).reshape(4, 4)
    clouds = ([], [])
    used = 0
    packet_times = []
    with (capture / "lidar.xyzi").open("rb") as handle:
        for packet in packets[::packet_stride]:
            frame = int(packet["frame"])
            t, east, north, yaw = poses[frame][:4]
            if abs(t - float(packet["timestamp_s"])) > 1e-5:
                raise ValueError(f"LiDAR timestamp mismatch at frame {frame}")
            count = int(packet["point_count"])
            handle.seek(int(packet["byte_offset"]))
            buf = handle.read(count * 16)
            if len(buf) != count * 16:
                raise ValueError(f"Incomplete LiDAR packet at frame {frame}")
            xyz = np.frombuffer(buf, dtype="<f4").reshape(-1, 4)[::point_stride, :3]
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            xy = (xyz @ mount[:3, :3].T + mount[:3, 3])[:, :2]
            ref = truth[frame]
            clouds[0].append(place(xy, float(ref["x_m"]), float(ref["y_m"]),
                                   np.deg2rad(float(ref["yaw_deg"]))))
            clouds[1].append(place(xy, east, north, yaw))
            packet_times.append(t)
            used += 1
    if not used:
        raise ValueError("No LiDAR packets matched the estimated trajectory.")
    cell = 0.25
    grids = [np.unique(np.floor(np.vstack(cloud) / cell).astype(np.int32), axis=0)
             for cloud in clouds]
    np.savez_compressed(output / "lidar_map_cells.npz", cell_size_m=cell,
                        truth_cells=grids[0], gnss_imu_cells=grids[1])
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(3, 1))
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharex=left, sharey=left)
    err = fig.add_subplot(grid[1, :])
    map_artists = []
    for ax, cells, title in zip((left, right), grids,
                               ("LiDAR with CARLA ego truth", "LiDAR with GNSS + IMU + wheel pose")):
        cloud_artist = ax.scatter(*((cells + 0.5) * cell).T, s=0.6, color="#6b7785")
        truth_line, = ax.plot(*a[:, 5:7].T, color="black", lw=1.3, label="Truth path")
        estimate_line, = ax.plot(*a[:, 2:4].T, color="#007a91", lw=1.1, label="Estimated path")
        map_artists.append((cloud_artist, truth_line, estimate_line))
        ax.set(title=title, xlabel="East (m)", ylabel="North (m)", aspect="equal")
        ax.legend(loc="best")
    rmse = np.sqrt(np.mean(a[:, 7]**2))
    p95 = np.percentile(a[:, 7], 95)
    yaw_rmse = np.sqrt(np.mean(a[:, 8]**2))
    error_artists = err.plot(a[:, 1] - a[0, 1], a[:, 7], color="#007a91")
    err.set(title=f"Horizontal ego error · RMSE {rmse:.3f} m · p95 {p95:.3f} m",
            xlabel="Time since sensor initialization (s)", ylabel="Error (m)")
    err.grid(alpha=0.25)
    fig.savefig(output / "lidar_map_comparison.png", dpi=150)
    metrics = dict(scored_poses=len(a), duration_s=a[-1, 1] - a[0, 1], lidar_packets=used,
                   horizontal_rmse_m=rmse, horizontal_p95_m=p95, yaw_rmse_deg=yaw_rmse,
                   horizontal_velocity_rmse_mps=float(np.sqrt(np.mean(np.square(velocity_errors)))))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Saved maps, poses and errors to {output}")
    if video_fps is not None:
        video = output / "lidar_map_comparison.mp4"
        render_video(fig, (left, right, err), map_artists, error_artists, clouds,
                     packet_times, a, cell, video, video_fps)
        print(f"Saved {video}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packet-stride", type=int, default=5)
    parser.add_argument("--point-stride", type=int, default=4)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--wheel-std-mps", type=float, default=0.20,
                        help="Wheel measurement standard deviation in m/s")
    args = parser.parse_args()
    if not np.isfinite(args.wheel_std_mps) or args.wheel_std_mps <= 0:
        parser.error("Wheel standard deviation must be finite and positive")
    if args.video_fps < 1:
        parser.error("Video FPS must be positive")
    if not args.no_video and not FFMpegWriter.isAvailable():
        parser.error("FFmpeg is required for video. Use --no-video for static outputs.")
    if min(args.packet_stride, args.point_stride) < 1:
        parser.error("Strides must be positive")
    meta = json.loads((args.capture / "metadata.json").read_text())

    for stream in meta["gnss_streams"].values():
        attrs = stream["attributes"]
        for key in ("noise_lat_stddev", "noise_lon_stddev", "noise_alt_stddev"):
            value = attrs[key]
            if isinstance(value, str) and value.startswith("ActorAttribute("):
                value = value.rsplit("value=", 1)[1].removesuffix(")")
            attrs[key] = float(value)
    if "20261125T175110_276395Z" != args.capture.resolve().name:
        parser.error("This comparison assumes the frame alignment of the joint 180 s capture.")
    poses = estimate(args.capture, meta, (0.0, 0.0, 0.0), args.wheel_std_mps)
    args.output.mkdir(parents=True, exist_ok=False)
    motion_path = args.output / "ego_motion_gnss_imu.csv"
    with motion_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", "timestamp_s", "east_m", "north_m", "yaw_rad",
                         "ve_mps", "vn_mps", "yaw_rate_radps"))
        writer.writerows((frame, *pose) for frame, pose in sorted(poses.items()))
    print(f"Saved {motion_path}", flush=True)
    evaluate(args.capture, args.output, meta, poses, args.packet_stride,
             args.point_stride, None if args.no_video else args.video_fps)


if __name__ == "__main__":
    main()
