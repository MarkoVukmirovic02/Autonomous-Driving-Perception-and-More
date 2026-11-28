import numpy as np


def dead_reckon_step(pose, forward_speed, yaw_rate, dt):
    """Advance (x, y, heading) by one Euler step. Angles are in radians."""
    x, y, heading = pose
    distance = forward_speed * dt

    return np.array([
        x + distance * np.cos(heading),
        y + distance * np.sin(heading),
        heading + yaw_rate * dt,
    ])

def dead_reckon_arc_step(pose, forward_speed, yaw_rate, dt):
    """Advance a planar pose with constant speed and yaw rate over dt."""
    x, y, heading = pose
    turn = yaw_rate * dt
    mid_heading = heading + turn / 2

    # NumPy uses sin(pi*x)/(pi*x).
    chord = forward_speed * dt * np.sinc(turn / (2 * np.pi))

    return np.array([
        x + chord * np.cos(mid_heading),
        y + chord * np.sin(mid_heading),
        heading + turn,
    ])

if __name__ == "__main__":

    predicted = dead_reckon_step(
        pose=(10.0, 5.0, np.pi / 2),
        forward_speed=2.0,
        yaw_rate=0.0,
        dt=0.1,
    )

    np.testing.assert_allclose(predicted, [10.0, 5.2, np.pi / 2])
    print(predicted)

    pose = np.array([10.0, 5.0, np.pi / 2])
    trajectory = [pose.copy()]

    arc_test = dead_reckon_arc_step(
        pose=(0.0, 0.0, 0.0),
        forward_speed=10.0,
        yaw_rate=0.2,
        dt=1.0,
    )
    np.testing.assert_allclose(
        arc_test, [50 * np.sin(0.2), 50 * (1 - np.cos(0.2)), 0.2]
    )
    print("Constant-turn arc test passed:", arc_test.round(4))

    for _ in range(10):
        pose = dead_reckon_step(pose, forward_speed=2.0, yaw_rate=0.0, dt=0.1)
        trajectory.append(pose.copy())

    np.testing.assert_allclose(trajectory[-1], [10.0, 7.0, np.pi / 2])
    print("Final pose:", trajectory[-1])

    # Ego pose at frame 242885 from sensor_poses.csv.
    initial_pose = np.array([
        -12.614977836608887,
        -61.12591552734375,
        np.deg2rad(0.5851666927337646),
    ])

    dt = 1746.6698869263782 - 1746.6198869256332
    vx, vy = 2.4509100914001465, 0.026089761406183243
    heading = initial_pose[2]
    forward_speed = vx * np.cos(heading) + vy * np.sin(heading)

    # Test the logged z angular rate as the planar yaw rate.
    yaw_rate = np.deg2rad(0.04707621410489082)

    predicted = dead_reckon_step(initial_pose, forward_speed, yaw_rate, dt)
    print(f"Forward speed: {forward_speed:.4f} m/s")
    print(f"Predicted position: ({predicted[0]:.5f}, {predicted[1]:.5f}) m")
    print(f"Predicted yaw: {np.rad2deg(predicted[2]):.6f} deg")

    true_x = -12.48784      # ego_x_m
    true_y = -61.12457        # ego_y_m
    true_yaw_deg = 0.587212  # ego_yaw_deg

    position_error_m = np.hypot(predicted[0] - true_x, predicted[1] - true_y)
    yaw_error_deg = (np.rad2deg(predicted[2]) - true_yaw_deg + 180) % 360 - 180
    recorded_yaw_change_deg = (true_yaw_deg - 0.5851666927337646 + 180) % 360 - 180

    print(f"Position error: {position_error_m:.6f} m")
    print(f"Heading error: {yaw_error_deg:+.6f} deg")
    print(f"Recorded yaw change: {recorded_yaw_change_deg:+.6f} deg")

    import csv
    from pathlib import Path

    capture = Path(
        "Perception/carla_data/radar_long_drive/20261117T113845_020839Z"
    )

    with (capture / "sensor_poses.csv").open(newline="") as file:
        poses = list(csv.DictReader(file))

    with (capture / "ego_kinematics.csv").open(newline="") as file:
        motion = {row["frame"]: row for row in csv.DictReader(file)}

    times = np.array([float(row["timestamp_s"]) for row in poses])
    yaw = np.unwrap(np.deg2rad([float(row["ego_yaw_deg"]) for row in poses]))

    steps = 20  # About one second at 20 Hz.
    yaw_changes = yaw[steps:] - yaw[:-steps]
    start = int(np.argmax(np.abs(yaw_changes)))
    end = start + steps

    integrated_yaw_deg = sum(
        float(motion[poses[k]["frame"]]["ego_wz_degps"])
        * (times[k + 1] - times[k])
        for k in range(start, end)
    )

    print(f"Turn window: {poses[start]['frame']} → {poses[end]['frame']}")
    print(f"Recorded yaw change:   {np.rad2deg(yaw_changes[start]):+.3f} deg")
    print(f"Integrated yaw change: {integrated_yaw_deg:+.3f} deg")

    true_xy = np.array([
        [float(row["ego_x_m"]), float(row["ego_y_m"])]
        for row in poses
    ])

    estimated = np.empty((len(poses), 3))
    estimated[0] = [*true_xy[0], yaw[0]]

    estimated_arc = np.empty_like(estimated)
    estimated_arc[0] = estimated[0]

    for k, dt in enumerate(np.diff(times)):
        row = motion[poses[k]["frame"]]
        vx = float(row["ego_vx_mps"])
        vy = float(row["ego_vy_mps"])

        # Use recorded yaw only to extract a forward-speed input
        # from CARLA's world-frame velocity.
        forward_speed = vx * np.cos(yaw[k]) + vy * np.sin(yaw[k])
        yaw_rate = np.deg2rad(float(row["ego_wz_degps"]))

        estimated[k + 1] = dead_reckon_step(
            estimated[k], forward_speed, yaw_rate, dt
        )

        estimated_arc[k + 1] = dead_reckon_arc_step(
            estimated_arc[k], forward_speed, yaw_rate, dt
        )

    np.testing.assert_allclose(estimated_arc[:, 2], estimated[:, 2])

    arc_error = np.linalg.norm(estimated_arc[:, :2] - true_xy, axis=1)
    print(
        f"Arc: RMSE {np.sqrt(np.mean(arc_error**2)):.3f} m, "
        f"final {arc_error[-1]:.3f} m, peak {arc_error.max():.3f} m"
    )

    position_error = np.linalg.norm(estimated[:, :2] - true_xy, axis=1)
    yaw_error_deg = (np.rad2deg(estimated[:, 2] - yaw) + 180) % 360 - 180

    print(f"\nIntegrated {len(poses) - 1:,} steps")
    print(f"Final position error: {position_error[-1]:.3f} m")
    print(f"Peak position error:  {position_error.max():.3f} m")
    print(f"Final yaw error:      {yaw_error_deg[-1]:+.3f} deg")
    print(f"Peak absolute yaw error: {np.abs(yaw_error_deg).max():.3f} deg")


    repo_root = Path(__file__).resolve().parents[1]
    output = repo_root / "ego_trajectory_comparison.csv"

    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame", "true_x_m", "true_y_m",
            "estimated_x_m", "estimated_y_m", "estimated_yaw_rad",
        ])
        for pose, truth, estimate in zip(poses, true_xy, estimated):
            writer.writerow([pose["frame"], *truth, *estimate])

    print(f"Saved {output}")

    import matplotlib.pyplot as plt

    elapsed_s = times - times[0]
    position_rmse = np.sqrt(np.mean(position_error**2))
    heading_rmse = np.sqrt(np.mean(yaw_error_deg**2))

    fig, (ax_pos, ax_yaw) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 6), layout="constrained"
    )
    fig.suptitle("Euler vs. exact arc · same CARLA motion inputs")

    ax_pos.plot(
        elapsed_s, position_error, color="tab:blue",
        label=f"Euler · RMSE {position_rmse:.3f} m",
    )
    ax_pos.plot(
        elapsed_s, arc_error, "--", color="tab:green",
        label=f"Exact arc · RMSE {np.sqrt(np.mean(arc_error**2)):.3f} m",
    )
    ax_pos.set(ylabel="Position error (m)", ylim=(0, None))
    ax_pos.legend()

    ax_yaw.plot(elapsed_s, yaw_error_deg, color="tab:orange")
    ax_yaw.axhline(0, color="gray", linewidth=0.8)
    ax_yaw.set(
        xlabel="Elapsed time (s)",
        ylabel="Signed heading error (°)",
        title=f"Shared heading estimate · Final error {yaw_error_deg[-1]:+.3f}°",
    )

    for axis in (ax_pos, ax_yaw):
        axis.grid(alpha=0.25)

    output = Path(__file__).resolve().parents[1] / "ego_dead_reckoning_error.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")


    recorded_yaw_estimate = np.empty_like(estimated)
    recorded_yaw_estimate[0] = estimated[0]

    for k, dt in enumerate(np.diff(times)):
        row = motion[poses[k]["frame"]]
        vx = float(row["ego_vx_mps"])
        vy = float(row["ego_vy_mps"])

        # Same forward-speed input as in the baseline.
        forward_speed = vx * np.cos(yaw[k]) + vy * np.sin(yaw[k])

        # yaw is already unwrapped and in radians.
        recorded_yaw_rate = (yaw[k + 1] - yaw[k]) / dt

        recorded_yaw_estimate[k + 1] = dead_reckon_step(
            recorded_yaw_estimate[k], forward_speed, recorded_yaw_rate, dt
        )

    print("\nHeading propagation A/B test")
    for label, trajectory in (
        ("A: logged yaw rate", estimated),
        ("B: recorded yaw increments", recorded_yaw_estimate),
    ):
        error_m = np.linalg.norm(trajectory[:, :2] - true_xy, axis=1)
        rmse_m = np.sqrt(np.mean(error_m**2))
        print(
            f"{label}: RMSE {rmse_m:.3f} m, "
            f"final {error_m[-1]:.3f} m, peak {error_m.max():.3f} m"
        )

    world_velocity = np.array([
        [float(motion[pose["frame"]]["ego_vx_mps"]),
         float(motion[pose["frame"]]["ego_vy_mps"])]
        for pose in poses
    ])

    displacement = world_velocity[:-1] * np.diff(times)[:, None]
    run_c_xy = np.vstack([
        true_xy[0],
        true_xy[0] + np.cumsum(displacement, axis=0),
    ])

    error_c = np.linalg.norm(run_c_xy - true_xy, axis=1)
    print(
        f"C: world velocity: RMSE {np.sqrt(np.mean(error_c**2)):.3f} m, "
        f"final {error_c[-1]:.3f} m, peak {error_c.max():.3f} m"
    )
