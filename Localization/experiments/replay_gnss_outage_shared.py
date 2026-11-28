"""Compare a gated North GNSS fault with a complete GNSS outage."""
import argparse
import copy
import csv
import json
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def settling_time(times, shift, end, tolerance=0.5, hold=2.0):
    """Time after fault removal to the start of a confirmed in-band interval."""
    start = None
    previous = None
    for t, error in zip(times, shift):
        if t < end:
            continue
        if previous is not None and t - previous > 0.015:
            start = None
        previous = t
        if abs(error) > tolerance:
            start = None
        elif start is None:
            start = t
        elif t - start >= hold - 1e-8:
            return float(start - end)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output-parent", type=Path, default=Path("results"))
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from Localization import ego_estimator as replay
    from Localization.measurement_models.gnss_specific.gnss_updates import (
        GnssStatus, GnssUpdates,
    )

    capture = args.capture
    meta = json.loads((capture / "metadata.json").read_text())
    nominal = meta["gnss_streams"]["nominal"]
    attrs = copy.deepcopy(nominal["attributes"])
    for key in ("noise_lat_stddev", "noise_lon_stddev", "noise_alt_stddev"):
        value = attrs[key]
        if isinstance(value, str) and value.startswith("ActorAttribute("):
            value = value.rsplit("value=", 1)[1].removesuffix(")")
        attrs[key] = float(value)
    meta["sensor_attributes"]["gnss"] = attrs
    wheel_std = float(meta["wheel_speed_proxy"]["stddev_mps"])

    georef = ET.parse(capture / "map.xodr").findtext(".//geoReference") or ""
    params = dict(re.findall(r"\+(\w+)=([^\s]+)", georef))
    if not all(key in params and float(params[key]) == 0.0 for key in ("lat_0", "lon_0")):
        raise SystemExit(f"This replay assumes the previous zero-origin map alignment: {georef}")

    if nominal["file"] != "gnss.csv":
        raise SystemExit("The nominal replay expects gnss.csv.")
    fix_frames = {float(row["timestamp_s"]): int(row["frame"])
                  for row in replay.rows(capture / nominal["file"])}

    truth = {int(r["frame"]): r for r in replay.rows(capture / "ground_truth.csv")}
    t_start = min(float(r["timestamp_s"]) for r in truth.values())
    start, end, gate, timeout = 100.0, 110.0, 5.99, 0.6
    args.output_parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="gnss_outage_comparison.", dir=args.output_parent))
    print(f"Output: {out}", flush=True)

    runs = {}
    for label in ("nominal", "north_bias", "outage"):
        print(f"Running {label}", flush=True)
        log = []
        statuses = {}
        class LoggedGnssUpdates(GnssUpdates):
            def update(self, ekf, timestamp_s, position_en_m, covariance_en_m2):
                prior = np.asarray(ekf.x)[:3].copy()
                decision = super().update(ekf, timestamp_s, position_en_m, covariance_en_m2)
                correction = np.asarray(ekf.x)[:3] - prior
                correction[2] = np.rad2deg(wrap(correction[2]))
                log.append((fix_frames[timestamp_s], timestamp_s - t_start,
                            "accepted" if decision.accepted else "rejected",
                            decision.nis, *correction, decision.reason))
                return decision

        policy = LoggedGnssUpdates(timeout_s=timeout, nis_limit=gate)

        def log_status(estimate):
            t = estimate.timestamp_s
            statuses[t] = (t - t_start, policy.status_at(t).value)

        def transform_fix(frame, timestamp, fix):
            t = timestamp - t_start
            window = start <= t < end
            if label == "outage" and window:
                log.append((frame, t, "unavailable", None, 0.0, 0.0, 0.0, "fix withheld by replay"))
                return None
            # Both fault branches reproduce the earlier East injection.
            return np.asarray(fix) + [
                5.0 if label != "nominal" and 60.0 <= t < 70.0 else 0.0,
                5.0 if label == "north_bias" and window else 0.0,
            ]

        poses = replay.estimate(
            capture, copy.deepcopy(meta), (0.0, 0.0, 0.0), wheel_std,
            shared_input=True, gnss_updates=policy, gnss_transform=transform_fix,
            on_estimate=log_status, parent_frame="capture_enu",
        )
        if label == "outage":
            timeout_at = next((t for t, status in statuses.values()
                               if start <= t < end and status == GnssStatus.UNAVAILABLE.value), None)
            if timeout_at is None:
                raise SystemExit("Shared GNSS policy did not report a timeout during the outage")
        runs[label] = (poses, log)
        write_csv(out / f"{label}_gnss_status.csv", ("frame", "time_s", "status"),
                  ((frame, *statuses[pose[0]]) for frame, pose in sorted(poses.items())))
        write_csv(
            out / f"{label}_gnss_updates.csv",
            ("frame", "time_s", "decision", "nis", "east_correction_m",
             "north_correction_m", "yaw_correction_deg", "reason"), log,
        )

    frames = sorted(runs["nominal"][0])
    times = np.array([float(truth[f]["timestamp_s"]) - t_start for f in frames])
    ground = np.array([
        [float(truth[f]["x_m"]), float(truth[f]["y_m"]),
         np.deg2rad(float(truth[f]["yaw_deg"]))] for f in frames
    ])
    during = (times >= start) & (times < end)
    lead_in = (times >= 95) & (times < start)
    if not np.any(during) or not np.any(lead_in) or times[-1] < end + 2:
        raise SystemExit("Capture does not cover the fault and recovery windows")

    estimates, errors = {}, {}
    for label, (poses, log) in runs.items():
        if poses.keys() != runs["nominal"][0].keys():
            raise SystemExit(f"{label}: pose frames differ")
        np.testing.assert_allclose([poses[f][0] - t_start for f in frames],
                                   times, rtol=0, atol=1e-5)
        estimates[label] = np.array([poses[f][1:4] for f in frames])
        error = estimates[label] - ground
        error[:, 2] = np.rad2deg(wrap(error[:, 2]))
        errors[label] = error
    np.testing.assert_allclose(estimates["north_bias"][times < start],
                               estimates["outage"][times < start], rtol=0, atol=1e-9)
    write_csv(
        out / "pose_errors.csv",
        ("frame", "time_s", *(f"{label}_{axis}" for label in errors
                              for axis in ("east_error_m", "north_error_m", "yaw_error_deg"))),
        ((frame, t, *(v for error in errors.values() for v in error[i]))
         for i, (frame, t) in enumerate(zip(frames, times))),
    )

    summary = {}
    for label, (_, log) in runs.items():
        error = errors[label]
        shift = error[:, :2] - errors["nominal"][:, :2]
        window_log = [row for row in log if start <= row[1] < end]
        if not window_log:
            raise SystemExit(f"{label}: no scheduled fixes during fault")
        if label == "outage" and any(row[2] != "unavailable" for row in window_log):
            raise SystemExit("Outage unexpectedly fused GNSS")
        first = next((row[1] - end for row in log if row[1] >= end and row[2] == "accepted"), None)
        summary[label] = {
            "accepted_fixes": sum(row[2] == "accepted" for row in window_log),
            "scheduled_fixes": len(window_log),
            "peak_abs_east_shift_vs_nominal_m": float(np.max(np.abs(shift[during, 0]))),
            "peak_abs_north_shift_vs_nominal_m": float(np.max(np.abs(shift[during, 1]))),
            "east_rmse_m": float(np.sqrt(np.mean(error[during, 0]**2))),
            "north_rmse_m": float(np.sqrt(np.mean(error[during, 1]**2))),
            "yaw_rmse_deg": float(np.sqrt(np.mean(error[during, 2]**2))),
            "first_accepted_healthy_fix_delay_s": first,
            "horizontal_recovery_delay_s": settling_time(times, np.linalg.norm(shift, axis=1), end),
        }
    bias_shift = errors["north_bias"][:, 0] - errors["nominal"][:, 0]
    outage_shift = errors["outage"][:, 0] - errors["nominal"][:, 0]
    ix = np.flatnonzero(during)[np.argmax(np.abs(bias_shift[during]))]
    report = {
        "comparison_window_s": [start, end],
        "nis_gate": gate,
        "gnss_timeout_s": timeout,
        "outage_timeout_at_s": timeout_at,
        "cases": summary,
        "at_peak_north_bias_east_excursion": {
            "time_s": float(times[ix]),
            "north_bias_east_shift_m": float(bias_shift[ix]),
            "outage_east_shift_m": float(outage_shift[ix]),
        },
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8))
    for i, (ax, title) in enumerate(zip(axes, ("East error (m)", "North error (m)", "Yaw error (°)"))):
        for label, error in errors.items():
            ax.plot(times, error[:, i], label=label.replace("_", " "), linewidth=1)
        ax.axvspan(start, end, color="grey", alpha=0.15)
        ax.set_ylabel(title)
        ax.set_xlim(95, 125)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time since capture start (s)")
    fig.tight_layout()
    fig.savefig(out / "outage_vs_north_bias.png", dpi=160)
    plt.close(fig)
    print(f"Saved plots, pose errors and GNSS corrections to {out}")


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


if __name__ == "__main__":
    main()
