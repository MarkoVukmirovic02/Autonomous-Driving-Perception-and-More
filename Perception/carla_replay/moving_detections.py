"""Aligned radar observations and fixed-world positions for birth."""
from Perception.tracking.types import (
    Measurement,
    MeasurementSpaceIdentity,
)

from .pipeline import SENSOR, cluster, measurement, preprocess
from .moving_geometry import WORLD_FRAME


POSITION_IDENTITY = MeasurementSpaceIdentity(
    name="planar_position",
    coordinates=("position_x_m", "position_y_m"),
    dimension=2,
)


def build_moving_detections(frame, geometry, cfg):
    """Preserve identical detection ordering in both measurement views."""
    if abs(frame.timestamp - geometry.timestamp_s) > 1e-8:
        raise ValueError("Frame and geometry timestamps differ")

    candidates = cluster(preprocess(frame.points, cfg), cfg)

    radar_measurements = []
    birth_measurements = []

    for candidate in candidates:
        native = measurement(candidate, frame.timestamp, cfg)

        position, covariance = geometry.radar_position_to_world(
            native.value,
            native.covariance,
        )

        radar_measurements.append(native)
        birth_measurements.append(
            Measurement(
                value=position,
                covariance=covariance,
                timestamp_s=frame.timestamp,
                coordinate_frame=WORLD_FRAME,
                measurement_space_identity=POSITION_IDENTITY,
                sensor_id=SENSOR,
            )
        )

    return candidates, radar_measurements, birth_measurements