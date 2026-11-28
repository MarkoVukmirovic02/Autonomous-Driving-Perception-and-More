"""Record known-pose LiDAR mapping data in an empty CARLA world."""
import argparse
import json
import math
import queue
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def capture(args, carla):
    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    if world.get_map().name.rsplit("/", 1)[-1] != args.town:
        raise RuntimeError(f"Load {args.town} in a dedicated CARLA session first.")

    def traffic():
        actors = world.get_actors()
        return list(actors.filter("vehicle.*")) + list(actors.filter("walker.pedestrian.*"))

    if traffic():
        raise RuntimeError("Use an empty world. Existing vehicles and pedestrians were left alone.")

    delta = 0.1
    frames = round(args.seconds / delta)
    if frames < 1 or not math.isclose(frames * delta, args.seconds):
        raise ValueError("Duration must be a positive multiple of 0.1 s.")
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError("Use an idle CARLA world in asynchronous mode before starting.")
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = delta
    settings.substepping = True
    settings.max_substep_delta_time = 0.01
    settings.max_substeps = 10

    library = world.get_blueprint_library()
    vehicle_bp = library.find("vehicle.tesla.model3")
    lidar_bp = library.find("sensor.lidar.ray_cast")
    config = {
        "channels": "32", "range": "50", "points_per_second": "128000",
        "rotation_frequency": "10", "horizontal_fov": "360", "sensor_tick": "0.0",
        "noise_stddev": "0.0", "dropoff_general_rate": "0.0",
        "dropoff_zero_intensity": "0.0",
    }
    for key, value in config.items():
        lidar_bp.set_attribute(key, value)
    spawn = world.get_map().get_spawn_points()[args.spawn_index]
    mount = carla.Transform(carla.Location(x=1.0, z=1.8))
    sensor_to_body = np.asarray(mount.get_matrix())
    incoming = queue.Queue()
    destination = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    destination.mkdir(parents=True)
    print(f"Recording to {destination}", flush=True)
    ego = lidar = tm = None
    try:
        world.apply_settings(settings)
        ego = world.spawn_actor(vehicle_bp, spawn)
        lidar = world.spawn_actor(lidar_bp, mount, attach_to=ego,
                                 attachment_type=carla.AttachmentType.Rigid)
        lidar.listen(incoming.put)
        tm = client.get_trafficmanager(args.tm_port)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(42)
        ego.set_autopilot(True, args.tm_port)
        tm.auto_lane_change(ego, False)
        tm.ignore_lights_percentage(ego, 100)
        tm.ignore_signs_percentage(ego, 100)

        offset = 0
        path_length = 0.0
        max_error = 0.0
        previous_position = None
        with (destination / "points.xyzi").open("wb") as points, (
            destination / "scans.jsonl"
        ).open("w") as scans:
            for index in range(frames):
                frame = world.tick()
                snapshot = world.get_snapshot()
                if snapshot.frame != frame:
                    raise RuntimeError("Another client may be ticking this world.")
                deadline = time.monotonic() + 15.0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"LiDAR frame {frame} did not arrive.")
                    try:
                        measurement = incoming.get(timeout=remaining)
                    except queue.Empty as exc:
                        raise TimeoutError(f"LiDAR frame {frame} did not arrive.") from exc
                    if measurement.frame >= frame:
                        break
                if measurement.frame != frame:
                    raise RuntimeError(f"Expected scan {frame}, got {measurement.frame}.")
                if any(actor.id != ego.id for actor in traffic()):
                    raise RuntimeError("Another vehicle or pedestrian entered the world.")

                body_to_world = np.asarray(snapshot.find(ego.id).get_transform().get_matrix())
                direct = np.asarray(measurement.transform.get_matrix())
                composed = body_to_world @ sensor_to_body
                raw = measurement.raw_data
                xyz = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)[:, :3]
                if len(xyz) == 0:
                    raise RuntimeError(f"Empty LiDAR scan at frame {frame}.")
                error = xyz @ (composed[:3, :3] - direct[:3, :3]).T
                error += composed[:3, 3] - direct[:3, 3]
                max_error = max(max_error, float(np.linalg.norm(error, axis=1).max()))
                if max_error > 0.01:
                    raise RuntimeError(f"Transform disagreement exceeds 1 cm at frame {frame}.")

                position = body_to_world[:3, 3]
                if previous_position is not None:
                    path_length += float(np.linalg.norm(position - previous_position))
                previous_position = position
                points.write(raw)
                scans.write(json.dumps({
                    "frame": frame, "timestamp_s": measurement.timestamp,
                    "byte_offset": offset, "point_count": len(xyz),
                    "body_to_world": body_to_world.tolist(),
                    "sensor_to_world": direct.tolist(),
                }) + "\n")
                offset += len(raw)
                if (index + 1) % 100 == 0 or index + 1 == frames:
                    print(f"Scans {index + 1}/{frames}, ego path {path_length:.1f} m", flush=True)
        if path_length < 1:
            raise RuntimeError("The ego vehicle did not complete a moving capture.")
        summary = {
            "map": args.town, "frames": frames, "fixed_delta_seconds": delta,
            "simulated_duration_s": frames * delta, "points": offset // 16,
            "path_length_m": path_length, "max_transform_error_m": max_error,
            "sensor_to_body": sensor_to_body.tolist(), "lidar_attributes": config,
            "coordinates": "CARLA native, x forward, y right, z up in local frames",
            "points_format": "little-endian float32 XYZI, metres for XYZ",
            "body_origin": "CARLA ego actor origin",
        }
        (destination / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    finally:
        try:
            if lidar is not None:
                lidar.stop()
                lidar.destroy()
        finally:
            try:
                if ego is not None:
                    ego.destroy()
            finally:
                try:
                    if tm is not None:
                        tm.set_synchronous_mode(False)
                finally:
                    world.apply_settings(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8051)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--output", type=Path, default=Path("lidar_runs"))
    args = parser.parse_args()
    import carla

    capture(args, carla)
