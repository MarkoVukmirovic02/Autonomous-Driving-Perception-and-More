"""Planar geometry for moving-ego radar replay.

Tracking frame:
    x = CARLA world X
    y = -CARLA world Y

Sensor coordinates:
    x forward, y left

Assumes ideal recorded ego geometry and planar motion.
Roll, pitch, and vertical velocity are omitted in this baseline.
"""
from dataclasses import dataclass

import numpy as np


WORLD_FRAME = "carla_world_xy_reflected"


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class PlanarSensorGeometry:
    timestamp_s: float
    position: np.ndarray
    velocity: np.ndarray
    yaw: float

    def __post_init__(self):
        timestamp = float(self.timestamp_s)
        yaw = float(self.yaw)
        position = np.array(self.position, dtype=float, copy=True)
        velocity = np.array(self.velocity, dtype=float, copy=True)

        if not np.isfinite(timestamp) or not np.isfinite(yaw):
            raise ValueError("Timestamp and yaw must be finite")

        for name, value in (
            ("position", position),
            ("velocity", velocity),
        ):
            if value.shape != (2,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite planar vector")
            value.setflags(write=False)

        object.__setattr__(self, "timestamp_s", timestamp)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "velocity", velocity)
        object.__setattr__(self, "yaw", wrap_angle(yaw))

    @property
    def rotation(self):
        """Sensor FLU coordinates -> fixed tracking coordinates."""
        c = np.cos(self.yaw)
        s = np.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    @classmethod
    def from_rows(cls, pose, kinematics):
        if int(pose["frame"]) != int(kinematics["frame"]):
            raise ValueError("Pose and kinematics frame IDs differ")

        timestamp = float(pose["timestamp_s"])
        if not np.isclose(
            timestamp,
            float(kinematics["timestamp_s"]),
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError("Pose and kinematics timestamps differ")

        sensor_position = np.array([
            float(pose["radar_x_m"]),
            -float(pose["radar_y_m"]),
        ])
        ego_position = np.array([
            float(pose["ego_x_m"]),
            -float(pose["ego_y_m"]),
        ])
        ego_velocity = np.array([
            float(kinematics["ego_vx_mps"]),
            -float(kinematics["ego_vy_mps"]),
        ])

        # Reflection changes the planar angular-velocity sign.
        yaw_rate = -np.deg2rad(float(kinematics["ego_wz_degps"]))
        lever_arm = sensor_position - ego_position

        rotational_velocity = yaw_rate * np.array([
            -lever_arm[1],
            lever_arm[0],
        ])

        return cls(
            timestamp_s=timestamp,
            position=sensor_position,
            velocity=ego_velocity + rotational_velocity,
            yaw=-np.deg2rad(float(pose["radar_yaw_deg"])),
        )

    def sensor_to_world_position(self, position):
        position = np.asarray(position, dtype=float)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("Expected a finite planar position")
        return self.position + self.rotation @ position

    def world_to_sensor_position(self, position):
        position = np.asarray(position, dtype=float)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("Expected a finite planar position")
        return self.rotation.T @ (position - self.position)

    def radar_prediction(self, cartesian_state):
        """Predict [range, left bearing, receding-positive range rate].

        Cartesian state ordering: [px, py, vx, vy].
        """
        x = np.asarray(cartesian_state, dtype=float)
        if x.shape != (4,) or not np.all(np.isfinite(x)):
            raise ValueError("Expected finite state [px, py, vx, vy]")

        relative_position = x[:2] - self.position
        distance = np.linalg.norm(relative_position)

        if distance < 1e-5:
            raise ValueError("Radar geometry undefined near sensor origin")

        local_position = self.rotation.T @ relative_position
        line_of_sight = relative_position / distance
        relative_velocity = x[2:] - self.velocity

        return np.array([
            distance,
            np.arctan2(local_position[1], local_position[0]),
            line_of_sight @ relative_velocity,
        ])

    def radar_jacobian(self, cartesian_state):
        """Jacobian of radar_prediction with respect to Cartesian state."""
        x = np.asarray(cartesian_state, dtype=float)
        # Validate state and reject singular geometry.
        self.radar_prediction(x)

        rho = x[:2] - self.position
        relative_velocity = x[2:] - self.velocity
        distance = np.linalg.norm(rho)
        unit = rho / distance
        rate = unit @ relative_velocity

        H = np.zeros((3, 4))
        H[0, :2] = unit
        H[1, :2] = np.array([-rho[1], rho[0]]) / distance**2
        H[2, :2] = (relative_velocity - rate * unit) / distance
        H[2, 2:] = unit

        return H

    def radar_position_to_world(self, z, covariance):
        """Convert radar position and its covariance for birth processing.

        Input z: [range, left bearing, range rate].
        Sensor geometry is treated as exact.
        Uses first-order polar-to-Cartesian covariance propagation.
        """
        z = np.asarray(z, dtype=float)
        covariance = np.asarray(covariance, dtype=float)

        if z.shape != (3,) or not np.all(np.isfinite(z)):
            raise ValueError("Expected a finite three-component radar vector")
        if z[0] <= 0:
            raise ValueError("Range must be positive")
        if (
            covariance.shape != (3, 3)
            or not np.all(np.isfinite(covariance))
        ):
            raise ValueError("Expected a finite 3x3 radar covariance")
        if not np.allclose(
            covariance, covariance.T, rtol=0, atol=1e-10
        ):
            raise ValueError("Radar covariance must be symmetric")
        if np.linalg.eigvalsh(covariance).min() < 0:
            raise ValueError("Radar covariance must be positive semidefinite")

        distance, bearing, _ = z
        c, s = np.cos(bearing), np.sin(bearing)

        local_position = distance * np.array([c, s])
        J = np.array([
            [c, -distance * s],
            [s, distance * c],
        ])

        rotation = self.rotation
        world_position = self.sensor_to_world_position(local_position)
        world_covariance = (
            rotation @ J @ covariance[:2, :2] @ J.T @ rotation.T
        )
        world_covariance = 0.5 * (
            world_covariance + world_covariance.T
        )

        return world_position, world_covariance