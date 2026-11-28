"""Replay a 10-second East GNSS bias with and without prefit NIS gating."""
import argparse
import copy
import csv
import inspect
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
    from Localization import maping_lidar as replay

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

    source = inspect.getsource(replay.estimate)
    for before, after in (
        ('rows(capture / "gnss.csv")', "rows(gnss_path)"),
        ("                ekf.update(a, R=b)",
         "                update_gnss(ekf, frame, t, a, b)"),
    ):
        if source.count(before) != 1:
            raise SystemExit(f"Estimator source changed near {before.strip()!r}")
        source = source.replace(before, after)
    compiled = compile(source, "<GNSS fault replay>", "exec")

    truth = {int(r["frame"]): r for r in replay.rows(capture / "ground_truth.csv")}
    t_start = min(float(r["timestamp_s"]) for r in truth.values())
    fault_start, fault_end, bias_m, gate = 60.0, 70.0, 5.0, 5.99
    if max(float(r["timestamp_s"]) - t_start for r in truth.values()) < fault_end + 2:
        raise SystemExit("Capture must extend at least two seconds after the fault ends.")

    args.output_parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="gnss_fault_10s.", dir=args.output_parent))
    print(f"Output: {out}", flush=True)
    runs = {}
    for gated in (False, True):
        mode = "gated" if gated else "ungated"
        for inject in (False, True):
            label = f"{'biased' if inject else 'nominal'}_{mode}"
            print(f"Running {label}", flush=True)
            log = []

            def update_gnss(ekf, frame, timestamp, fix, covariance):
                elapsed = timestamp - t_start
                active = inject and fault_start <= elapsed < fault_end
                measurement = np.asarray(fix) + [bias_m if active else 0.0, 0.0]
                predicted = ekf.predict_measurement(R=covariance)
                innovation = measurement - predicted.mean
                nis = float(innovation @ np.linalg.solve(predicted.covariance, innovation))
                if not np.isfinite(nis):
                    raise ValueError(f"Non-finite GNSS NIS at frame {frame}")
                accepted = not gated or nis <= gate
                if accepted:
                    ekf.update(measurement, R=covariance)
                log.append((frame, elapsed, int(active), *innovation, nis, int(accepted)))

            namespace = dict(vars(replay), gnss_path=capture / nominal["file"],
                             update_gnss=update_gnss)
            exec(compiled, namespace)
            poses = namespace["estimate"](
                capture, copy.deepcopy(meta), (0.0, 0.0, 0.0), wheel_std,
            )
            if not poses or not log:
                raise SystemExit(f"{label}: no replay data")
            runs[label] = (poses, np.asarray(log))
            write_csv(out / f"{label}_innovations.csv",
                      ("frame", "time_s", "fault_active", "innovation_east_m",
                       "innovation_north_m", "nis", "accepted"), log)

    frames = sorted(runs["nominal_ungated"][0])
    fix_frames = runs["nominal_ungated"][1][:, 0]
    times = np.array([float(truth[f]["timestamp_s"]) - t_start for f in frames])
    truth_east = np.array([float(truth[f]["x_m"]) for f in frames])
    errors = {}
    for label, (poses, log) in runs.items():
        if poses.keys() != runs["nominal_ungated"][0].keys():
            raise SystemExit(f"{label}: pose frames differ")
        np.testing.assert_array_equal(log[:, 0], fix_frames)
        np.testing.assert_allclose([poses[f][0] - t_start for f in frames],
                                   times, rtol=0, atol=1e-5)
        errors[label] = np.array([poses[f][1] for f in frames]) - truth_east

    fault = (times >= fault_start) & (times < fault_end)
    summary = {}
    shifts = {}
    for mode in ("ungated", "gated"):
        baseline, biased = f"nominal_{mode}", f"biased_{mode}"
        if not np.any(fault) or not np.any(times < fault_start):
            raise SystemExit("Replay does not cover the fault and its lead-in")
        shift = errors[biased] - errors[baseline]
        shifts[mode] = shift
        np.testing.assert_allclose(shift[times < fault_start], 0.0, atol=1e-9)
        log = runs[biased][1]
        bad_fixes = log[:, 2] == 1
        if not np.any(bad_fixes):
            raise SystemExit("No GNSS fixes received during the fault window")
        accepted_after = log[(log[:, 1] >= fault_end) & (log[:, -1] == 1), 1]
        nominal_log = runs[baseline][1]
        summary[mode] = {
            "peak_abs_east_shift_m": float(np.max(np.abs(shift[fault]))),
            "east_rmse_during_fault_m": float(np.sqrt(np.mean(errors[biased][fault]**2))),
            "biased_fixes_accepted": int(log[bad_fixes, -1].sum()),
            "biased_fixes_total": int(bad_fixes.sum()),
            "nominal_fixes_rejected": int(np.count_nonzero(nominal_log[:, -1] == 0)),
            "nominal_fixes_total": len(nominal_log),
            "first_accepted_healthy_fix_delay_s": (
                float(accepted_after[0] - fault_end) if accepted_after.size else None
            ),
            "east_recovery_delay_s": settling_time(times, shift, fault_end),
        }

    write_csv(out / "east_errors.csv",
              ("frame", "time_s", *(f"{label}_east_error_m" for label in errors),
               "ungated_shift_m", "gated_shift_m"),
              zip(frames, times, *errors.values(), shifts["ungated"], shifts["gated"]))
    report = {"fault_window_s": [fault_start, fault_end], "east_bias_m": bias_m,
              "nis_gate": gate, "recovery_band_m": 0.5, "recovery_hold_s": 2.0,
              "results": summary}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8))
    for mode, color in (("ungated", "tab:orange"), ("gated", "tab:blue")):
        axes[0].plot(times, errors[f"biased_{mode}"], color=color, label=f"Biased, {mode}")
        axes[0].plot(times, errors[f"nominal_{mode}"], color=color, linestyle=":",
                     label=f"Nominal, {mode}")
        axes[1].plot(times, shifts[mode], color=color, label=mode)
        log = runs[f"biased_{mode}"][1]
        axes[2].plot(log[:, 1], log[:, -2], color=color, label=mode, alpha=0.8)
        if mode == "gated":
            rejected = log[log[:, -1] == 0]
            axes[2].scatter(rejected[:, 1], rejected[:, -2], s=12, color=color,
                            marker="x", label="Rejected")
    axes[0].set_ylabel("East ego error (m)")
    axes[1].axhspan(-0.5, 0.5, color="grey", alpha=0.15)
    axes[1].set_ylabel("Shift vs nominal (m)")
    axes[2].axhline(gate, color="black", linestyle="--", label="Gate 5.99")
    axes[2].set_ylabel("Prefit GNSS NIS")
    axes[2].set_xlabel("Time since capture start (s)")
    for ax in axes:
        ax.axvspan(fault_start, fault_end, color="tab:red", alpha=0.08)
        ax.set_xlim(50, 95)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "gnss_fault_recovery.png", dpi=160)
    plt.close(fig)
    print(f"Saved metrics, plot and CSVs to {out}")


if __name__ == "__main__":
    main()
