"""Replay separate East and North GNSS biases with and without prefit NIS gating."""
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
    faults = (("East", 60.0, 70.0, 5.0, 0.0),
              ("North", 100.0, 110.0, 0.0, 5.0))
    fault_start, fault_end = faults[0][1], faults[-1][2]
    gate = 5.99
    if max(float(r["timestamp_s"]) - t_start for r in truth.values()) < fault_end + 2:
        raise SystemExit("Capture must extend at least two seconds after the fault ends.")

    args.output_parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="gnss_east_north.", dir=args.output_parent))
    print(f"Output: {out}", flush=True)
    runs = {}
    for gated in (False, True):
        mode = "gated" if gated else "ungated"
        for inject in (False, True):
            label = f"{'biased' if inject else 'nominal'}_{mode}"
            print(f"Running {label}", flush=True)
            log = []
            statuses = []
            status = "GNSS updates accepted"
            streak = 0

            def update_gnss(ekf, frame, timestamp, fix, covariance):
                elapsed = timestamp - t_start
                nonlocal status, streak
                bias = next(((east, north) for _, start, end, east, north in faults
                             if inject and start <= elapsed < end), (0.0, 0.0))
                active = any(bias)
                measurement = np.asarray(fix) + bias
                predicted = ekf.predict_measurement(R=covariance)
                innovation = measurement - predicted.mean
                nis = float(innovation @ np.linalg.solve(predicted.covariance, innovation))
                if not np.isfinite(nis):
                    raise ValueError(f"Non-finite GNSS NIS at frame {frame}")
                accepted = not gated or nis <= gate
                if accepted:
                    ekf.update(measurement, R=covariance)
                log.append((frame, elapsed, int(active), *innovation, nis, int(accepted)))
                if gated:
                    streak = max(streak, 0) + 1 if accepted else min(streak, 0) - 1
                    previous_status = status
                    if streak <= -3:
                        status = "GNSS unreliable — IMU + wheel"
                    elif not accepted and status != "GNSS unreliable — IMU + wheel":
                        status = "GNSS fix rejected — IMU + wheel"
                    elif accepted and status != "GNSS updates accepted":
                        status = ("GNSS updates accepted" if streak >= 5
                                  else "GNSS reacquiring — accepted fixes fused")
                    statuses.append((frame, elapsed, status, nis, int(accepted)))
                    if status != previous_status:
                        print(f"[{elapsed:6.2f} s] {status} (NIS {nis:.2f})", flush=True)

            namespace = dict(vars(replay), gnss_path=capture / nominal["file"],
                             update_gnss=update_gnss)
            exec(compiled, namespace)
            poses = namespace["estimate"](
                capture, copy.deepcopy(meta), (0.0, 0.0, 0.0), wheel_std,
            )
            if not poses or not log:
                raise SystemExit(f"{label}: no replay data")
            runs[label] = (poses, np.asarray(log))
            if gated:
                write_csv(out / f"{label}_status.csv",
                          ("frame", "time_s", "status", "nis", "accepted"), statuses)
                if inject:
                    playback = statuses
            write_csv(out / f"{label}_innovations.csv",
                      ("frame", "time_s", "fault_active", "innovation_east_m",
                       "innovation_north_m", "nis", "accepted"), log)

    frames = sorted(runs["nominal_ungated"][0])
    fix_frames = runs["nominal_ungated"][1][:, 0]
    times = np.array([float(truth[f]["timestamp_s"]) - t_start for f in frames])
    truth_xy = np.array([[float(truth[f][axis]) for axis in ("x_m", "y_m")] for f in frames])
    errors = {}
    for label, (poses, log) in runs.items():
        if poses.keys() != runs["nominal_ungated"][0].keys():
            raise SystemExit(f"{label}: pose frames differ")
        np.testing.assert_array_equal(log[:, 0], fix_frames)
        np.testing.assert_allclose([poses[f][0] - t_start for f in frames],
                                   times, rtol=0, atol=1e-5)
        errors[label] = np.array([poses[f][1:3] for f in frames]) - truth_xy

    summary = {}
    shifts = {}
    for mode in ("ungated", "gated"):
        baseline, biased = f"nominal_{mode}", f"biased_{mode}"
        shift = errors[biased] - errors[baseline]
        shifts[mode] = shift
        np.testing.assert_allclose(shift[times < fault_start], 0.0, atol=1e-9)
        nominal_log = runs[baseline][1]
        log = runs[biased][1]
        summary[mode] = {
            "nominal_fixes_rejected": int(np.count_nonzero(nominal_log[:, -1] == 0)),
            "nominal_fixes_total": len(nominal_log),
            "faults": {},
        }
        for axis_index, (axis, start, end, _, _) in enumerate(faults):
            next_start = faults[axis_index + 1][1] if axis_index + 1 < len(faults) else np.inf
            during = (times >= start) & (times < end)
            biased_fixes = (log[:, 1] >= start) & (log[:, 1] < end) & (log[:, 2] == 1)
            if not np.any(during) or not np.any(biased_fixes):
                raise SystemExit(f"Replay does not cover {axis} fault")
            healthy = log[(log[:, 1] >= end) & (log[:, 1] < next_start) & (log[:, -1] == 1), 1]
            recovery = (times >= end) & (times < next_start)
            summary[mode]["faults"][axis] = {
                "peak_abs_axis_shift_m": float(np.max(np.abs(shift[during, axis_index]))),
                "horizontal_rmse_m": float(np.sqrt(np.mean(np.sum(errors[biased][during]**2, axis=1)))),
                "biased_fixes_accepted": int(log[biased_fixes, -1].sum()),
                "biased_fixes_total": int(biased_fixes.sum()),
                "first_accepted_healthy_fix_delay_s": float(healthy[0] - end) if healthy.size else None,
                "axis_recovery_delay_s": settling_time(
                    times[recovery], shift[recovery, axis_index], end,
                ),
            }

    report = {"faults": [{"axis": axis, "start_s": start, "end_s": end,
                          "bias_en_m": [e, n]} for axis, start, end, e, n in faults],
              "nis_gate": gate, "recovery_band_m": 0.5, "recovery_hold_s": 2.0,
              "results": summary}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    write_csv(
        out / "ego_errors.csv",
        ("frame", "time_s", *(f"{label}_{axis}_error_m" for label in errors for axis in ("east", "north"))),
        ((frame, t, *(value for data in errors.values() for value in data[i]))
         for i, (frame, t) in enumerate(zip(frames, times))),
    )

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8))
    for mode, color in (("ungated", "tab:orange"), ("gated", "tab:blue")):
        for i, ax in enumerate(axes[:2]):
            ax.plot(times, shifts[mode][:, i], color=color, label=mode)
        log = runs[f"biased_{mode}"][1]
        axes[2].plot(log[:, 1], log[:, -2], color=color, label=mode, alpha=0.8)
    axes[0].set_ylabel("East shift vs nominal (m)")
    axes[1].set_ylabel("North shift vs nominal (m)")
    axes[2].axhline(gate, color="black", linestyle="--", label="Gate 5.99")
    axes[2].set_ylabel("Prefit GNSS NIS")
    axes[2].set_xlabel("Time since capture start (s)")
    for ax in axes:
        for axis, start, end, _, _ in faults:
            ax.axvspan(start, end, color="tab:red", alpha=0.08, label=f"{axis} injection")
        ax.set_xlim(50, 130)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "gnss_axis_faults.png", dpi=160)
    plt.close(fig)

    frame_indices = {frame: i for i, frame in enumerate(frames)}
    samples = []
    for frame, t, status, nis, accepted in playback:
        i = frame_indices[frame]
        samples.append([round(t, 3), status, round(nis, 2), accepted,
                        round(float(errors["biased_gated"][i, 0]), 2),
                        round(float(errors["biased_gated"][i, 1]), 2)])
    (out / "gnss_status.html").write_text(DASHBOARD.replace("__SAMPLES__", json.dumps(samples)))
    print(f"Saved metrics, plot, CSVs and interactive playback to {out}")


DASHBOARD = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>GNSS fault replay</title>
<style>
body{font:16px system-ui;background:#111827;color:#e5e7eb;max-width:760px;margin:4rem auto;padding:0 1rem}
section{background:#1f2937;padding:1.4rem;border-radius:12px;margin:1rem 0}
input{width:100%}button{padding:.5rem 1rem}dt{color:#aab4c5}dd{margin:0 0 .75rem;font-variant-numeric:tabular-nums}
</style>
<h1>GNSS fault replay</h1>
<p>Gated localization · East bias 60–70 s · North bias 100–110 s</p>
<button type="button" id="play">Play</button>
<label for="seek">Replay time</label><input id="seek" type="range" min="0" value="0">
<section><h2 id="status"></h2><dl id="details"></dl></section>
<script>
const samples=__SAMPLES__;
const seek=document.getElementById('seek'), play=document.getElementById('play');
seek.max=samples.length-1;
function render(){
  const [t,state,nis,accepted,e,n]=samples[Number(seek.value)];
  seek.setAttribute('aria-valuetext',t.toFixed(2)+' seconds');
  document.getElementById('status').textContent=state;
  document.getElementById('status').style.color=accepted?'#86efac':'#fbbf24';
  document.getElementById('details').innerHTML=
    `<dt>Capture time</dt><dd>${t.toFixed(2)} s</dd>
     <dt>Current GNSS update</dt><dd>${accepted?'Accepted':'Rejected'} · NIS ${nis.toFixed(2)} / 5.99</dd>
     <dt>Ego error vs CARLA truth</dt><dd>East ${e.toFixed(2)} m · North ${n.toFixed(2)} m</dd>`;
}
let timer=null;
function pause(){clearInterval(timer);timer=null;play.textContent='Play';}
play.onclick=()=>{
  if(timer!==null){pause();return;}
  if(Number(seek.value)===Number(seek.max)) seek.value=0;
  render();play.textContent='Pause';
  timer=setInterval(()=>{
    if(Number(seek.value)===Number(seek.max)){pause();return;}
    seek.value=Number(seek.value)+1;render();
  },200);
};
seek.oninput=render;
render();
</script></html>"""


if __name__ == "__main__":
    main()
