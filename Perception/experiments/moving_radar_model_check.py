"""Run: python3 -m Perception.experiments.moving_radar_model_check"""
import numpy as np

from Perception.carla_replay.moving_geometry import (
    PlanarSensorGeometry,
    wrap_angle,
)
from Perception.carla_replay.moving_radar_model import MovingRadarModel


def main():
    geometry = PlanarSensorGeometry(
        timestamp_s=1.0,
        position=np.array([10., -3.]),
        velocity=np.array([4., 0.5]),
        yaw=0.3,
    )
    R = np.diag([0.8**2, np.deg2rad(1.5)**2, 0.3**2])

    speed = 5.0
    heading = 0.4
    vx = speed * np.cos(heading)
    vy = speed * np.sin(heading)

    states = {
        "CV": np.array([35., 8., vx, vy]),
        "CA": np.array([35., 8., vx, vy, 0., 0.]),
        "CTRV": np.array([35., 8., speed, heading, 0.1]),
        "CTRA": np.array([35., 8., speed, 0.2, heading, 0.1]),
    }

    expected = geometry.radar_prediction([35., 8., vx, vy])

    for kind, state in states.items():
        model = MovingRadarModel(kind, R, geometry)

        np.testing.assert_allclose(
            model.predict_measurement(state),
            expected,
        )

        numerical = np.zeros((3, state.size))
        epsilon = 1e-5

        for column in range(state.size):
            offset = np.zeros_like(state)
            offset[column] = epsilon

            difference = (
                model.predict_measurement(state + offset)
                - model.predict_measurement(state - offset)
            )
            difference[1] = wrap_angle(difference[1])
            numerical[:, column] = difference / (2 * epsilon)

        np.testing.assert_allclose(
            model.jacobian(state),
            numerical,
            rtol=1e-6,
            atol=1e-8,
        )
        print(f"{kind}: prediction and native Jacobian passed.")

    # Updating observation geometry must affect predictions without
    # modifying the object's fixed-world state.
    model = MovingRadarModel("CV", R, geometry)
    state = states["CV"].copy()
    before = state.copy()
    initial_prediction = model.predict_measurement(state)

    changed_geometry = PlanarSensorGeometry(
        timestamp_s=1.1,
        position=geometry.position + np.array([1., 0.]),
        velocity=geometry.velocity,
        yaw=geometry.yaw + 0.1,
    )
    model.set_geometry(changed_geometry)

    np.testing.assert_allclose(
        model.predict_measurement(state),
        changed_geometry.radar_prediction(state),
    )
    assert not np.allclose(
        initial_prediction,
        model.predict_measurement(state),
    )
    np.testing.assert_array_equal(state, before)
    print("Geometry replacement preserves the fixed-world state.")

    print("\nAll moving-radar model checks passed.")


if __name__ == "__main__":
    main()