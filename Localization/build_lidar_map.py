#points.xyzi : xS lidars forward axis in meters
#              yS lidars position axis in meters
#              zS position along lidars up axis in meters
#              intensity: simulated strength of the return

# these represent the PoS(xS,yS,zS)


import json
from pathlib import Path

import numpy as np


def transform_points(points, transform):
    """Apply a 4×4 rigid transform to an (N, 3) array of points."""
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return points @ rotation.T + translation


def main():
    capture = Path(__file__).resolve().parent.parent / "lidar_capture"
    metadata = json.loads((capture / "metadata.json").read_text())
    sensor_to_body = np.asarray(metadata["sensor_to_body"])

    with (capture / "scans.jsonl").open() as scans:
        scan = json.loads(next(scans))

    with (capture / "points.xyzi").open("rb") as raw_points:
        raw_points.seek(scan["byte_offset"])
        xyzi = np.fromfile(
            raw_points, dtype="<f4", count=4 * scan["point_count"]
        ).reshape(scan["point_count"], 4)

    points_sensor = xyzi[:, :3]
    body_to_world = np.asarray(scan["body_to_world"])

    print(f"Frame {scan['frame']}: {len(points_sensor):,} LiDAR hits")
    print("First point in sensor coordinates:", points_sensor[0])

    # Your turn: compute points_body, then points_world.
    # Print the first point in each frame.
    p_sensor_body = sensor_to_body[:3, 3]  # p_S^B
    p_ego_world = body_to_world[:3, 3]    # p_ego^W
    rotation_body_to_world = body_to_world[:3, :3]  # R_B^W
    rotation_sensor_to_body = sensor_to_body[:3, :3]  # R_S^B
    p_object_sensor = points_sensor[0]  # One LiDAR hit, shape (3,)

    p_sensor_world = p_ego_world + rotation_body_to_world @ p_sensor_body
    rotation_sensor_to_world = rotation_body_to_world @ rotation_sensor_to_body

    p_object_world = p_sensor_world + rotation_sensor_to_world @ p_object_sensor

    print("LiDAR origin in world coordinates:", p_sensor_world)
    print("First hit in world coordinates:", p_object_world)
    #we then append it in some world coordinates, and use for plotting on map.


    # Allocate one XYZ row per recorded hit, backed by a file on disk.
    output = capture / "world_points.npy"
    map_points = np.lib.format.open_memmap(
        output,
        mode="w+",
        dtype=np.float32,
        shape=(metadata["points"], 3),
    )

    cursor = 0
    with (capture / "scans.jsonl").open() as scans, (
        capture / "points.xyzi"
    ).open("rb") as raw_points:
        for line in scans:
            scan = json.loads(line)
            count = scan["point_count"]
            raw_points.seek(scan["byte_offset"])
            xyzi = np.fromfile(
                raw_points, dtype="<f4", count=4 * count
            ).reshape(count, 4)

            points_sensor = xyzi[:, :3]
            body_to_world = np.asarray(scan["body_to_world"])

            points_body = transform_points(points_sensor, sensor_to_body)
            points_world = transform_points(points_body, body_to_world)

            map_points[cursor:cursor + count] = points_world
            cursor += count

    if cursor != len(map_points):
        raise ValueError(f"Expected {len(map_points):,} points, wrote {cursor:,}")

    map_points.flush()
    print(f"Saved {cursor:,} world points to {output}")

if __name__ == "__main__":
    main()