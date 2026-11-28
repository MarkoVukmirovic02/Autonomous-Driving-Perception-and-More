"""Run: python3 -m Perception.experiments.birth_motion_check"""
import numpy as np

from Perception.carla_replay.birth_motion import birth_motion_evidence
from Perception.carla_replay.moving_geometry import PlanarSensorGeometry
from Perception.tracking.types import Measurement


def observations(rates):
    return [
        Measurement(
            value=np.array([30., 0., rate]),
            covariance=np.diag([0.8**2, 0.02**2, 0.3**2]),
            timestamp_s=1.0,
        )
        for rate in rates
    ]


def main():
    stationary_sensor = PlanarSensorGeometry(
        timestamp_s=1.0,
        position=np.zeros(2),
        velocity=np.zeros(2),
        yaw=0.0,
    )

    allowed, speed, std = birth_motion_evidence(
        observations([0., 0.2, 2., -2.]),
        stationary_sensor,
    )
    np.testing.assert_array_equal(
        allowed, [False, False, True, True]
    )
    np.testing.assert_allclose(std, 0.3)

    moving_sensor = PlanarSensorGeometry(
        timestamp_s=1.0,
        position=np.zeros(2),
        velocity=np.array([4., 0.]),
        yaw=0.0,
    )

    # Static object: measured -4, compensated 0.
    # Moving objects: compensated +2 and -2.
    allowed, speed, _ = birth_motion_evidence(
        observations([-4., -2., -6.]),
        moving_sensor,
    )
    np.testing.assert_allclose(speed, [0., 2., -2.])
    np.testing.assert_array_equal(allowed, [False, True, True])

    allowed, speed, std = birth_motion_evidence(
        [], stationary_sensor
    )
    assert allowed.size == speed.size == std.size == 0

    print("All birth-motion checks passed.")


if __name__ == "__main__":
    main()