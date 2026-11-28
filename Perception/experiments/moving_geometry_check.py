"""Run: python3 -m Perception.experiments.moving_geometry_check"""
import numpy as np

from Perception.carla_replay.moving_geometry import (
    PlanarSensorGeometry,
    wrap_angle,
)


def main():
    geometry = PlanarSensorGeometry(
        timestamp_s=1.0,
        position=np.array([10., -3.]),
        velocity=np.array([4., 0.]),
        yaw=0.3,
    )

    # Coordinate transforms must invert one another.
    local = np.array([20., 2.])
    world = geometry.sensor_to_world_position(local)
    np.testing.assert_allclose(
        geometry.world_to_sensor_position(world),
        local,
        atol=1e-12,
    )
    print("Position-transform round trip passed.")

    # A stationary object ahead of a moving sensor approaches the sensor.
    straight = PlanarSensorGeometry(
        timestamp_s=1.0,
        position=np.zeros(2),
        velocity=np.array([4., 0.]),
        yaw=0.0,
    )
    np.testing.assert_allclose(
        straight.radar_prediction([20., 0., 0., 0.]),
        [20., 0., -4.],
    )

    # Equal object and sensor velocity gives zero geometric range rate.
    np.testing.assert_allclose(
        straight.radar_prediction([20., 0., 4., 0.]),
        [20., 0., 0.],
    )
    print("Relative range-rate checks passed.")

    # Validate the analytic Jacobian against numerical differentiation.
    state = np.array([35., 8., -2., 1.])
    analytic = geometry.radar_jacobian(state)
    numerical = np.zeros((3, 4))
    epsilon = 1e-5

    for column in range(4):
        offset = np.zeros(4)
        offset[column] = epsilon

        difference = (
            geometry.radar_prediction(state + offset)
            - geometry.radar_prediction(state - offset)
        )
        difference[1] = wrap_angle(difference[1])
        numerical[:, column] = difference / (2 * epsilon)

    np.testing.assert_allclose(
        analytic, numerical, rtol=1e-6, atol=1e-8
    )
    print("Radar Jacobian finite-difference check passed.")

    # A two-metre forward lever arm rotating at one radian/s moves left.
    pose = {
        "frame": 1,
        "timestamp_s": 1.0,
        "radar_x_m": 2.0,
        "radar_y_m": 0.0,
        "ego_x_m": 0.0,
        "ego_y_m": 0.0,
        "radar_yaw_deg": 0.0,
    }
    kinematics = {
        "frame": 1,
        "timestamp_s": 1.0,
        "ego_vx_mps": 0.0,
        "ego_vy_mps": 0.0,
        "ego_wz_degps": -np.rad2deg(1.0),
    }
    mounted = PlanarSensorGeometry.from_rows(pose, kinematics)
    np.testing.assert_allclose(mounted.velocity, [0., 2.])
    print("Reflected angular velocity and lever-arm check passed.")

    # At bearing zero, bearing noise becomes transverse position uncertainty.
    R = np.diag([0.5**2, 0.02**2, 0.3**2])
    position, covariance = straight.radar_position_to_world(
        [50., 0., 0.], R
    )
    np.testing.assert_allclose(position, [50., 0.])
    np.testing.assert_allclose(
        covariance,
        np.diag([0.25, 50.0**2 * 0.02**2]),
    )
    print("Birth-position covariance conversion passed.")

    print("\nAll moving-sensor geometry checks passed.")


if __name__ == "__main__":
    main()