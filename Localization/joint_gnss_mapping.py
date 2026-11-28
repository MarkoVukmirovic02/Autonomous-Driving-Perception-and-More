"""Build joint-video ego, map and GNSS status from one gated replay."""
import argparse
import csv
import inspect
import json
import math
from pathlib import Path
import random
import textwrap



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wheel-std-mps", type=float, default=.20)
    parser.add_argument("--fault-seed", type=int, help="Inject reproducible faults for the demo.")
    args = parser.parse_args()
    if not math.isfinite(args.wheel_std_mps) or args.wheel_std_mps <= 0:
        parser.error("Wheel standard deviation must be finite and positive.")
    if args.capture.resolve().name != "20261125T175110_276395Z":
        parser.error("This replay uses the joint capture's established ENU alignment.")

    from Localization import maping_lidar as replay
    from Localization.measurement_models.gnss_specific.gnss_updates import GnssUpdates

    meta = json.loads((args.capture / "metadata.json").read_text())
    policy = GnssUpdates(timeout_s=.6)
    status_rows = {}
    faults = []
    if args.fault_seed is not None:
        rng = random.Random(args.fault_seed)
        for base, kind in ((35, "east_bias"), (75, "north_scatter"), (115, "outage")):
            start = base + rng.uniform(0, 12)
            faults.append((start, start + rng.uniform(6, 12), kind))
        origin_time = float(replay.rows(args.capture / "ground_truth.csv")[0]["timestamp_s"])

    current_decision = None

    def update_gnss(ekf, t, fix, covariance):
        nonlocal current_decision
        for start, end, kind in faults:
            if start <= t - origin_time < end:
                if kind == "outage":
                    return
                delta = (5., 0.) if kind == "east_bias" else (0., rng.gauss(0., 5.))
                fix = fix + delta
                break
        current_decision = policy.update(ekf, t, fix, covariance)

    def log_status(frame, t):
        status = policy.status_at(t).value
        decision = current_decision if current_decision and current_decision.timestamp_s == t else None
        if decision is None and frame in status_rows and status_rows[frame][0] == t:
            return
        status_rows[frame] = (t, status, decision.nis if decision else "",
                              int(decision.accepted) if decision else "")

    source = textwrap.dedent(inspect.getsource(replay.estimate))
    for old, new in (
        ("                ekf.update(a, R=b)", "                update_gnss(ekf, t, a, b)"),
        ("            poses[frame] = save_pose(t)",
         "            poses[frame] = save_pose(t)\n            log_status(frame, t)"),
    ):
        if source.count(old) != 1:
            raise SystemExit(f"Estimator source changed near {old.strip()!r}")
        source = source.replace(old, new)
    namespace = dict(vars(replay), update_gnss=update_gnss, log_status=log_status)
    exec(compile(source, "<joint GNSS replay>", "exec"), namespace)
    poses = namespace["estimate"](args.capture, meta, (0., 0., 0.), args.wheel_std_mps)
    if not status_rows or not any(row[3] != "" for row in status_rows.values()):
        raise SystemExit("No GNSS decisions recorded.")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "gnss_fault_schedule.json").write_text(json.dumps({
        "seed": args.fault_seed,
        "windows": [{"start_s": start, "end_s": end, "kind": kind}
                    for start, end, kind in faults],
    }, indent=2) + "\n")

    def write(name, header, records):
        with (args.output / name).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(records)

    write("ego_motion_gnss_imu.csv",
          ("frame", "timestamp_s", "east_m", "north_m", "yaw_rad", "ve_mps", "vn_mps", "yaw_rate_radps"),
          ((frame, *pose) for frame, pose in sorted(poses.items())))
    write("gnss_status.csv", ("frame", "timestamp_s", "status", "nis", "accepted"),
          ((frame, *status_rows.get(frame, (pose[0], "GNSS initialization", "", "")))
           for frame, pose in sorted(poses.items())))
    replay.evaluate(args.capture, args.output, meta, poses, 5, 4, None)
    print(f"Saved gated ego motion, GNSS status and LiDAR maps to {args.output}")


if __name__ == "__main__":
    main()
