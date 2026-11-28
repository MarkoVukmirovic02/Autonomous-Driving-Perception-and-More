"""Native-state radar observation models with moving-sensor geometry."""
import numpy as np

from Perception.measurement_models.nonlinear.nonlinear_base import (
    NonlinearMeasurementModel,
)
from .moving_geometry import PlanarSensorGeometry
from .pipeline import IDENTITY


class MovingRadarModel(NonlinearMeasurementModel):
    name = "Moving-sensor planar radar"
    measurement_dim = 3
    angle_indices = (1,)
    measurement_space_identity = IDENTITY

    def __init__(self, kind, covariance, geometry):
        dimensions = {"CV": 4, "CA": 6, "CTRV": 5, "CTRA": 6}

        if kind not in dimensions:
            raise ValueError(f"Unknown motion model: {kind}")
        if not isinstance(geometry, PlanarSensorGeometry):
            raise TypeError("Expected PlanarSensorGeometry")

        self.kind = kind
        self.state_dim = dimensions[kind]
        self._R = self.validate_covariance(covariance)
        self.geometry = geometry

    def set_geometry(self, geometry):
        if not isinstance(geometry, PlanarSensorGeometry):
            raise TypeError("Expected PlanarSensorGeometry")
        self.geometry = geometry

    def measurement_noise(self):
        return self._R.copy()

    def cartesian(self, state):
        """Convert native state to [px, py, vx, vy]."""
        state = self.validate_state(state)

        if self.kind in ("CV", "CA"):
            return state[:4].copy()

        heading_index = 3 if self.kind == "CTRV" else 4
        heading = state[heading_index]
        speed = state[2]

        return np.array([
            state[0],
            state[1],
            speed * np.cos(heading),
            speed * np.sin(heading),
        ])

    def _predict_measurement(self, state):
        return self.geometry.radar_prediction(self.cartesian(state))

    def jacobian(self, state):
        state = self.validate_state(state)

        # Derivative of Cartesian position/velocity with respect to
        # this mode's native state.
        D = np.zeros((4, self.state_dim))
        D[:2, :2] = np.eye(2)

        if self.kind in ("CV", "CA"):
            D[2:4, 2:4] = np.eye(2)
        else:
            heading_index = 3 if self.kind == "CTRV" else 4
            heading = state[heading_index]
            speed = state[2]

            D[2, 2] = np.cos(heading)
            D[3, 2] = np.sin(heading)
            D[2, heading_index] = -speed * np.sin(heading)
            D[3, heading_index] = speed * np.cos(heading)

        H = self.geometry.radar_jacobian(self.cartesian(state))
        return self.validate_jacobian(H @ D)