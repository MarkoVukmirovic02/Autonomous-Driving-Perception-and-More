"""Six-state planar ego estimator for CARLA replay."""
import csv
from itertools import groupby

import numpy as np


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def estimate(
    capture, meta, origin_geo, wheel_std, *,
    on_estimate=None, parent_frame=None, body_frame="ego",
    shared_input=False, gnss_updates=None, gnss_transform=None,
):
    from Localization.measurement_models.gnss_specific._geodesy import (
        ecef_to_enu_rotation, geodetic_to_ecef,
    )
    from Localization.measurement_models.gnss_specific.gnss import (
        predict_gnss, prepare_gnss_fix,
    )
    from Perception.filters.extended_kalman_filter import ExtendedKalmanFilter

    mount = np.asarray(meta["sensor_to_body_matrices"]["gnss"]).reshape(4, 4)
    offset = mount[:2, 3]
    noise = meta["sensor_attributes"]["gnss"]
    R_geo = np.diag(np.square([
        np.deg2rad(float(noise["noise_lat_stddev"])),
        np.deg2rad(float(noise["noise_lon_stddev"])),
        float(noise["noise_alt_stddev"]),
    ]))
    origin = geodetic_to_ecef(*origin_geo)
    rotation = ecef_to_enu_rotation(*origin_geo[:2])
    fixes = []
    for row in rows(capture / "gnss.csv"):
        z, R = prepare_gnss_fix(
            np.deg2rad(float(row["latitude_deg"])),
            np.deg2rad(float(row["longitude_deg"])),
            float(row["altitude_m"]), R_geo, origin, rotation,
        )
        fixes.append((float(row["timestamp_s"]), int(row["frame"]), z, R))
    first_time, _, first_z, _ = fixes[0]
    for start, (t0, frame0, z0, R0) in enumerate(fixes[1:], 1):
        displacement = z0 - first_z
        if t0 - first_time >= 2.0 and np.linalg.norm(displacement) >= 10.0:
            break
    else:
        raise ValueError("GNSS initialization did not reach 10 m displacement.")
    yaw = np.arctan2(displacement[1], displacement[0])
    wheel = []
    for row in rows(capture / "wheel_speed_proxy.csv"):
        t = float(row["timestamp_s"])
        speed = float(row["speed_mps"])
        if not np.isfinite([t, speed]).all():
            raise ValueError(f"Invalid wheel measurement at frame {row['frame']}")
        if wheel and t <= wheel[-1][0]:
            raise ValueError("Wheel timestamps must be strictly increasing.")
        wheel.append((t, int(row["frame"]), speed))

    wheel_at_start = [sample for sample in wheel if sample[0] <= t0]
    if not wheel_at_start or t0 - wheel_at_start[-1][0] > 0.03:
        raise ValueError("No recent wheel speed at GNSS initialization.")
    speed = wheel_at_start[-1][2]
    body = z0 - predict_gnss([0, 0, yaw, 0], offset)[0]
    motion = np.zeros(2)

    def transition(x, dt):
        east, north, yaw, speed, gyro_bias, accel_bias = x
        accel = motion[0] - accel_bias
        distance = speed * dt + 0.5 * accel * dt**2
        return np.array([
            east + distance * np.cos(yaw), north + distance * np.sin(yaw),
            yaw + (motion[1] - gyro_bias) * dt, speed + accel * dt,
            gyro_bias, accel_bias,
        ])

    def transition_jacobian(x, dt):
        c, s = np.cos(x[2]), np.sin(x[2])
        distance = x[3] * dt + 0.5 * (motion[0] - x[5]) * dt**2
        F = np.eye(6)
        F[:2, 2] = distance * np.array([-s, c])
        F[:2, 3] = dt * np.array([c, s])
        F[:2, 5] = -0.5 * dt**2 * np.array([c, s])
        F[2, 4] = -dt
        F[3, 5] = -dt
        return F

    wheel_update = False
    # The shared EKF has a fixed observation dimension. The second wheel
    # channel has zero residual and zero Jacobian, so the update is scalar.
    wheel_covariance = np.diag([wheel_std**2, 1.0])
    wheel_jacobian = np.zeros((2, 6))
    wheel_jacobian[0, 3] = 1.0

    def observation(x):
        if wheel_update:
            return np.array([x[3], 0.0])
        return predict_gnss(x[[0, 1, 2, 4]], offset)[0]

    def observation_jacobian(x):
        if wheel_update:
            return wheel_jacobian
        H = np.zeros((2, 6))
        H[:, :3] = predict_gnss(x[[0, 1, 2, 4]], offset)[1][:, :3]
        return H

    P = np.diag([1, 1, np.deg2rad(15)**2, 3.0**2, 0.02**2, 0.5**2])
    P[:2, :2] = R0
    P[3, 3] = wheel_std**2
    process = np.diag(np.square([0.15, 0.15, 0.04, 1.5, 0.003, 0.1]))
    ekf = ExtendedKalmanFilter(
        x0=np.r_[body, yaw, speed, 0, 0], P0=P, R=R0,
        Q=lambda x, dt: process * dt,
        f=transition, jacobian_f=transition_jacobian,
        h=observation, jacobian_h=observation_jacobian,
        measurement_dim=2, state_angle_indices=(2,), measurement_angle_indices=(),
    )
    rejected = 0

    def set_motion(accel, rate):
        nonlocal rejected
        if not np.isfinite(rate):
            raise ValueError("Non-finite gyro reading.")
        motion[1] = rate
        if np.isfinite(accel) and abs(accel) <= 20:
            motion[0] = accel
        else:
            rejected += 1

    events = [(t, frame, 2, z, R) for t, frame, z, R in fixes[start + 1:]]
    events.extend((t, frame, 1, speed, None) for t, frame, speed in wheel if t > t0)
    wheel_updates = 0
    for row in rows(capture / "imu.csv"):
        t = float(row["timestamp_s"])
        accel, rate = float(row["ax_mps2"]), float(row["gz_radps"])
        if t <= t0:
            set_motion(accel, rate)
        else:
            events.append((t, int(row["frame"]), 0, accel, rate))
    events.sort(key=lambda event: (event[0], event[2]))
    def save_pose(timestamp):
        east, north, yaw, speed, gyro_bias, _ = ekf.x
        return (
            timestamp, east, north, yaw,
            speed * np.cos(yaw), speed * np.sin(yaw),
            motion[1] - gyro_bias,
        )

    if on_estimate is not None:
        from Localization.types import PlanarEgoState

        if parent_frame is None:
            raise ValueError("parent_frame is required when publishing ego estimates")

        def publish(t):
            if shared_input:
                on_estimate(shared.estimate())
                return
            snapshot = PlanarEgoState(ekf.x, ekf.P)
            on_estimate(snapshot.to_estimate(
                t, parent_frame=parent_frame, body_frame=body_frame,
                body_yaw_rate_radps=float(motion[1] - ekf.x[4]),
            ))

    if shared_input:
        from Perception.tracking.types import Measurement
        from Localization.planar_estimator import GNSS, IMU, WHEEL, PlanarEgoEstimator

        def apply_wheel(speed, covariance):
            nonlocal wheel_update
            noise = wheel_covariance if covariance is None else np.diag([covariance[0, 0], 1.0])
            wheel_update = True
            try:
                ekf.update(np.array([speed, 0.0]), R=noise)
            finally:
                wheel_update = False

        shared = PlanarEgoEstimator(
            ekf, t0, parent_frame=parent_frame or "capture_enu", body_frame=body_frame,
            set_motion=set_motion, update_wheel=apply_wheel,
            yaw_rate=lambda: float(motion[1] - ekf.x[4]),
            gnss_updates=gnss_updates,
        )
    elif gnss_updates is not None:
        raise ValueError("gnss_updates requires shared_input=True")

    poses = {frame0: save_pose(t0)}
    if on_estimate is not None:
        publish(t0)
    prev = t0
    for t, group in groupby(events, key=lambda event: event[0]):
        if shared_input:
            shared.advance_to(t)
        else:
            ekf.predict(t - prev)
        prev = t
        for _, frame, kind, a, b in group:
            if shared_input and kind == 2 and gnss_transform is not None:
                a = gnss_transform(frame, t, a)
                if a is None:
                    poses[frame] = save_pose(t)
                    continue
            if shared_input:
                identity, frame_id, value, covariance = (
                    (IMU, body_frame, [a, b], None) if kind == 0 else
                    (WHEEL, body_frame, [a], None) if kind == 1 else
                    (GNSS, shared.parent_frame, a, b)
                )
                if kind == 0 and not np.isfinite(a):
                    # Preserve the recorder's hold-last-acceleration rule.
                    rejected += 1
                    value = [motion[0], b]
                shared.process(Measurement(
                    value=value, covariance=covariance, timestamp_s=t,
                    coordinate_frame=frame_id, measurement_space_identity=identity,
                ))
                wheel_updates += int(kind == 1)
            elif kind == 0:
                set_motion(a, b)
            elif kind == 1:
                wheel_update = True
                try:
                    ekf.update(np.array([a, 0.0]), R=wheel_covariance)
                finally:
                    wheel_update = False
                wheel_updates += 1
            else:
                ekf.update(a, R=b)
            poses[frame] = save_pose(t)
        if on_estimate is not None:
            publish(t)
    print(f"Estimated {len(poses):,} poses after GNSS initialization; "
          f"applied {wheel_updates:,} wheel updates and held acceleration for "
          f"{rejected} invalid or over-limit samples.", flush=True)
    return poses
