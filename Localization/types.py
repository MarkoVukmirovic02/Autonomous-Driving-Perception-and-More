"""Shared localization outputs and the current planar ego-state layout."""

from dataclasses import dataclass
from enum import IntEnum
from math import isfinite

import numpy as np


class PlanarStateIndex(IntEnum):
    """ENU body-origin state ordering and SI units."""

    EAST_M = 0
    NORTH_M = 1
    YAW_RAD = 2
    FORWARD_SPEED_MPS = 3
    GYRO_Z_BIAS_RADPS = 4
    ACCEL_X_BIAS_MPS2 = 5


def _array(value, shape, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    result.setflags(write=False)
    return result


def _covariance(value, dimension):
    covariance = _array(value, (dimension, dimension), "covariance")
    if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-10):
        raise ValueError("covariance must be symmetric")
    covariance = (covariance + covariance.T) * 0.5
    tolerance = 1e-10 * max(1.0, np.max(np.abs(covariance)))
    if np.linalg.eigvalsh(covariance)[0] < -tolerance:
        raise ValueError("covariance must be positive semidefinite")
    covariance.setflags(write=False)
    return covariance


@dataclass(frozen=True)
class EgoEstimate:
    """Body pose and optional twist at one measurement-clock epoch.

    Rotation maps body vectors to the parent frame. The optional 6x6 pose
    covariance uses [position in parent axes, small rotation in parent axes].
    Position errors are additive at the body origin. Orientation errors are
    left perturbations of the published rotation. Covariance may be singular
    for constrained models. pose_dofs identifies the supported coordinates
    so consumers can distinguish planar constraints from measured precision.
    Optional velocity and angular velocity are in parent axes, with linear
    velocity evaluated at the same body origin as position.
    """

    timestamp_s: float
    parent_frame: str
    body_frame: str
    position_m: np.ndarray
    rotation_body_to_parent: np.ndarray
    pose_covariance: np.ndarray | None = None
    velocity_mps: np.ndarray | None = None
    angular_velocity_radps: np.ndarray | None = None
    pose_dofs: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

    def __post_init__(self):
        if not isfinite(self.timestamp_s):
            raise ValueError("timestamp_s must be finite")
        for frame in (self.parent_frame, self.body_frame):
            if not isinstance(frame, str) or not frame.strip():
                raise ValueError("frame identifiers must be nonempty strings")
        if self.parent_frame == self.body_frame:
            raise ValueError("parent and body frames must be distinct")
        dofs = tuple(self.pose_dofs)
        if (not dofs or any(type(i) is not int or not 0 <= i < 6 for i in dofs)
                or len(dofs) != len(set(dofs))):
            raise ValueError("pose_dofs must contain distinct indices in [0, 5]")
        object.__setattr__(self, "pose_dofs", dofs)
        rotation = _array(self.rotation_body_to_parent, (3, 3), "rotation")
        if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-8)
                or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-8)):
            raise ValueError("rotation must be a proper orthonormal matrix")
        object.__setattr__(self, "rotation_body_to_parent", rotation)
        object.__setattr__(self, "position_m", _array(self.position_m, (3,), "position"))
        if self.pose_covariance is not None:
            covariance = _covariance(self.pose_covariance, 6)
            inactive = sorted(set(range(6)) - set(dofs))
            if np.any(covariance[inactive, :] != 0):
                raise ValueError("unsupported pose coordinates must have zero covariance")
            object.__setattr__(self, "pose_covariance", covariance)
        for field in ("velocity_mps", "angular_velocity_radps"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _array(value, (3,), field))


@dataclass(frozen=True)
class PlanarEgoState:
    """Snapshot of the existing EKF in PlanarStateIndex order."""

    x: np.ndarray
    P: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "x", _array(self.x, (6,), "planar state"))
        object.__setattr__(self, "P", _covariance(self.P, 6))

    def to_estimate(self, timestamp_s, *, parent_frame, body_frame,
                    body_yaw_rate_radps=None):
        """Embed SE(2) in SE(3) with zero height, roll and pitch by convention."""
        east, north, yaw, forward_speed, _, _ = self.x
        c, s = np.cos(yaw), np.sin(yaw)
        planar_indices = (0, 1, 5)
        pose_covariance = np.zeros((6, 6))
        pose_covariance[np.ix_(planar_indices, planar_indices)] = self.P[:3, :3]
        return EgoEstimate(
            timestamp_s=timestamp_s, parent_frame=parent_frame, body_frame=body_frame,
            position_m=[east, north, 0.0],
            rotation_body_to_parent=[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            pose_covariance=pose_covariance,
            velocity_mps=[forward_speed * c, forward_speed * s, 0.0],
            angular_velocity_radps=(None if body_yaw_rate_radps is None
                                    else [0.0, 0.0, body_yaw_rate_radps]),
            pose_dofs=planar_indices,
        )
