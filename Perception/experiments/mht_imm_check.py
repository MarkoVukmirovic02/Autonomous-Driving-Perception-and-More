from time import perf_counter

import numpy as np

from Perception.experiments import gnn_four_objects as scenario
from Perception.tracking.gating import Gating
from Perception.tracking.mht import AssociationHypothesis, mht_scan
from Perception.tracking.types import Measurement


def main():
    truth_seed, init_seed, measurement_seed = (
        np.random.SeedSequence(0).spawn(3)
    )

    truth_rng = np.random.default_rng(truth_seed)
    init_rng = np.random.default_rng(init_seed)
    measurement_rng = np.random.default_rng(measurement_seed)

    _, truth, _, _ = scenario.generate_truth(truth_rng)

    tracks = tuple(
        scenario.build_tracks(truth[0].copy(), init_rng)
    )

    parent = AssociationHypothesis(
        history=(),
        log_weight=0.0,
        tracks=tracks,
    )

    scans, _ = scenario.generate_scans(
        truth,
        scenario.OBSERVATION_LOWER.copy(),
        scenario.OBSERVATION_UPPER.copy(),
        measurement_rng,
    )

    identity = tracks[0].measurement_space_identity
    frame = tracks[0].measurement_frame

    gating = Gating(
        gate_probability=0.99,
        measurement_dim=2,
    )

    # Start at the initial time. mht_scan performs prediction.
    bank = [parent]
    errors = []
    scan_seconds = []

    for k, raw_measurements in enumerate(scans[:25]):
        measurements = [
            Measurement(
                value=item.value,
                covariance=item.covariance,
                measurement_space_identity=identity,
                coordinate_frame=frame,
            )
            for item in raw_measurements
        ]

        start = perf_counter()

        bank = mht_scan(
            bank,
            measurements,
            dt=scenario.DT,
            gating=gating,
            detection_probability=scenario.PD,
            clutter_intensity=scenario.CLUTTER_INTENSITY,
            max_hypotheses=5,
        )

        elapsed = perf_counter() - start
        scan_seconds.append(elapsed)

        best = max(bank, key=lambda h: h.log_weight)

        positions = np.array([
            track.state_snapshot().x[:2]
            for track in best.tracks
        ])

        assert np.all(np.isfinite(positions))
        assert all(len(h.history) == k + 1 for h in bank)

        weight_sum = sum(
            np.exp(h.log_weight) for h in bank
        )
        np.testing.assert_allclose(weight_sum, 1.0)

        for hypothesis in bank:
            for track in hypothesis.tracks:
                state = track.state_snapshot()

                assert np.all(np.isfinite(state.x))
                assert np.all(np.isfinite(state.P))

                np.testing.assert_allclose(
                    track.mode_probabilities.sum(),
                    1.0,
                )

        errors.append(
            np.linalg.norm(
                positions - truth[k + 1, :, :2],
                axis=1,
            )
        )

        print(
            f"Scan {k + 1}: "
            f"retained={len(bank)}, "
            f"weight sum={weight_sum:.6f}, "
            f"time={elapsed:.3f} s",
            flush=True,
        )

    if not errors:
        raise RuntimeError("No scans were evaluated")

    errors = np.asarray(errors)

    print("Scans evaluated:", len(errors))
    print(
        "RMSE per target [m]:",
        np.sqrt(np.mean(errors**2, axis=0)),
    )
    print(
        "Overall position RMSE [m]:",
        float(np.sqrt(np.mean(errors**2))),
    )
    print(
        "Mean MHT scan time [s]:",
        float(np.mean(scan_seconds)),
    )


if __name__ == "__main__":
    main()