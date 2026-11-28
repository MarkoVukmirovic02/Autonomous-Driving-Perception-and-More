"""Paired four-car IMM-GNN / IMM-JPDA / IMM-MHT experiments.

Install in Perception/experiments, beside gnn_four_objects.py. Uses the current
learning implementation's mht_scan without replacing its algorithm.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import uuid

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy

from Perception.experiments import gnn_four_objects as scenario
from Perception.tracking.gating import Gating
from Perception.tracking.jpda import imm_jpda_update
from Perception.tracking.mht import AssociationHypothesis, mht_scan
from Perception.tracking.types import Measurement

POLICIES = ('gnn', 'jpda', 'mht')


def write_json(path, payload):
    """Same-directory atomic replacement so completion markers are never partial."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def code_fingerprint():
    """Include supplied scenario, tracker, filters and models for safe resume."""
    root = Path(scenario.__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        if '__pycache__' not in path.parts:
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    # Also covers this runner when invoked from outside the package in tests.
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def snapshot_tracks(tracks):
    result = {}
    for i, track in enumerate(tracks):
        result[f'track_{i}_probabilities'] = track.mode_probabilities.copy()
        for j, adapter in enumerate(track.filters):
            state = adapter.state_snapshot()
            result[f'track_{i}_mode_{j}_x'] = state.x.copy()
            result[f'track_{i}_mode_{j}_P'] = state.P.copy()
    return result


def input_arrays(times, truth, scans, origins, tracks):
    sizes = np.asarray([len(scan) for scan in scans], dtype=np.int64)
    flat = [measurement for scan in scans for measurement in scan]
    return dict(
        times=np.asarray(times), truth=np.asarray(truth),
        scan_offsets=np.concatenate(([0], np.cumsum(sizes))),
        measurement_values=(np.stack([z.value for z in flat]) if flat else np.empty((0, 2))),
        measurement_covariances=(np.stack([z.covariance for z in flat]) if flat else np.empty((0, 2, 2))),
        origins=(np.concatenate(origins).astype(np.int64) if origins else np.empty(0, np.int64)),
        **snapshot_tracks(tracks),
    )


def array_fingerprint(arrays):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(arrays[key])
        digest.update(key.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def canonical_scans(raw_scans, tracks, scan_times):
    identity = tracks[0].measurement_space_identity
    frame = tracks[0].measurement_frame
    if identity is None or identity.dimension != 2:
        raise ValueError('This experiment requires the declared 2D planar-position measurement model')
    if any(t.measurement_space_identity != identity or t.measurement_frame != frame for t in tracks):
        raise ValueError('Targets must share the same observation coordinates/frame')
    # The supplied scenario emits world planar-position values. This explicitly
    # adapts that known contract; no coordinate transformation is performed.
    return [[Measurement(
        value=item.value, covariance=item.covariance,
        timestamp_s=float(time), coordinate_frame=frame,
        measurement_space_identity=identity,
    ) for item in scan] for time, scan in zip(scan_times, raw_scans)]


def prepare_seed(seed, max_scans):
    truth_seed, init_seed, measurement_seed = np.random.SeedSequence(seed).spawn(3)
    times, truth, _, _ = scenario.generate_truth(np.random.default_rng(truth_seed))
    initial_rng = np.random.default_rng(init_seed)
    init_state = copy.deepcopy(initial_rng.bit_generator.state)
    tracks = tuple(scenario.build_tracks(truth[0].copy(), initial_rng))
    raw, origins = scenario.generate_scans(
        truth, scenario.OBSERVATION_LOWER.copy(), scenario.OBSERVATION_UPPER.copy(),
        np.random.default_rng(measurement_seed),
    )
    steps = len(raw) if max_scans is None else min(max_scans, len(raw))
    if steps < 1:
        raise ValueError('Scenario contains no scans')
    if len(origins) != len(raw) or len(times) != len(raw)+1 or len(truth) != len(raw)+1:
        raise ValueError('Scenario time/truth/scan lengths are inconsistent')
    times, truth = np.asarray(times[:steps+1]), np.asarray(truth[:steps+1])
    if not np.allclose(np.diff(times), scenario.DT, rtol=0, atol=1e-9):
        raise ValueError('Scenario time spacing disagrees with DT')
    if len(tracks) != 4:
        raise ValueError('Expected the four-car scenario to build four IMM tracks')
    origins = [np.asarray(x, dtype=int) for x in origins[:steps]]
    scans = canonical_scans(raw[:steps], tracks, times[1:])
    for scan, labels in zip(scans, origins):
        if labels.shape != (len(scan),) or np.any((labels < -1) | (labels >= len(tracks))):
            raise ValueError('Invalid evaluation-only detection origins')
        for i in range(len(tracks)):
            if np.count_nonzero(labels == i) > 1:
                raise ValueError('Scenario violates point-target observation assumption')
    return times, truth, scans, origins, init_state, tracks


def record_hard_mass(event, labels, count):
    """0 miss; 1 correct target; 2 other target; 3 clutter. Evaluation only."""
    mass = np.zeros((count, 4))
    used = [j for j in event if j]
    if len(set(used)) != len(used):
        raise RuntimeError('Nonexclusive association')
    for i, j in enumerate(event):
        category = 0 if j == 0 else 1 if labels[j-1] == i else 3 if labels[j-1] == -1 else 2
        mass[i, category] = 1.
    return mass


def run_policy(seed, policy, times, truth, scans, origins, init_state, initial_tracks,
               folder, args, scan_hash):
    folder.mkdir(parents=True, exist_ok=True)
    # Rebuild with the identical RNG state instead of relying on cross-policy
    # filter copies. Verify every native initial mean/covariance/probability.
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(init_state)
    tracks = tuple(scenario.build_tracks(truth[0].copy(), rng))
    actual, reference = snapshot_tracks(tracks), snapshot_tracks(initial_tracks)
    if actual.keys() != reference.keys():
        raise RuntimeError('Initialization layout differs between policies')
    for key in reference:
        np.testing.assert_array_equal(actual[key], reference[key])
    scans = copy.deepcopy(scans)
    steps, count = len(scans), len(tracks)
    modes = len(tracks[0].filters)
    gating = Gating(args.gate_probability, 2)
    bank = [AssociationHypothesis(history=(), log_weight=0., tracks=tracks)]
    estimates = np.zeros((steps, count, 2))
    covariances = np.zeros((steps, count, 2, 2))
    probabilities = np.zeros((steps, count, modes))
    masses = np.zeros((steps, count, 4))
    durations = np.zeros(steps)
    retained = np.ones(steps, dtype=int)
    best_weights = np.ones(steps)
    assignments = np.full((steps, count), -1, dtype=int)  # JPDA is soft, no hard event.
    decisions, progress = [], []
    write_json(folder/'status.json', dict(status='running', completed_scans=0, total_scans=steps))
    print(f'seed={seed} {policy}: starting {steps} scans', flush=True)
    for k, measurements in enumerate(scans):
        # This message appears before potentially expensive MHT computation.
        print(f'seed={seed} {policy}: scan {k+1}/{steps} starting', flush=True)
        start = perf_counter()
        if policy == 'mht':
            bank = mht_scan(
                bank, measurements, dt=scenario.DT, gating=gating,
                detection_probability=scenario.PD,
                clutter_intensity=scenario.CLUTTER_INTENSITY,
                max_hypotheses=args.max_hypotheses,
            )
            if not bank or len(bank) > args.max_hypotheses:
                raise RuntimeError('Invalid MHT retained bank size')
            np.testing.assert_allclose(sum(np.exp(h.log_weight) for h in bank), 1., atol=1e-10)
            if any(len(h.history) != k+1 for h in bank):
                raise RuntimeError('MHT history length mismatch')
            best = max(bank, key=lambda h: h.log_weight)
            tracks = best.tracks
            event = tuple(int(x) for x in best.history[-1])
            retained[k], best_weights[k] = len(bank), np.exp(best.log_weight)
        else:
            for track in tracks:
                track.predict(scenario.DT)
            distances, valid = gating.validate(tracks, measurements)
            if policy == 'gnn':
                matches, _, _, _ = scenario.associate_retained_candidates(
                    tracks, measurements, distances, valid, scenario.CLUTTER_INTENSITY)
                selected = {}
                for i, j in matches:
                    i, j = int(i), int(j)
                    if i in selected or not 0 <= i < count or not 0 <= j < len(measurements):
                        raise RuntimeError('Invalid GNN assignment')
                    selected[i] = j
                event = tuple(selected.get(i, -1)+1 for i in range(count))
                if len({j for j in event if j}) != sum(j > 0 for j in event):
                    raise RuntimeError('Nonexclusive GNN assignment')
                for i, j in enumerate(event):
                    if j:
                        tracks[i].update_measurement(measurements[j-1])
            else:
                beta, _, _ = imm_jpda_update(
                    tracks, measurements, valid, detection_probability=scenario.PD,
                    clutter_intensity=scenario.CLUTTER_INTENSITY,
                )
                np.testing.assert_allclose(beta.sum(axis=1), 1., atol=1e-10)
                if np.any(beta[:, 1:].sum(axis=0) > 1.+1e-10):
                    raise RuntimeError('JPDA marginal exclusivity violation')
        durations[k] = perf_counter()-start
        # Origin labels are used only BELOW the estimator calls for evaluation.
        labels = origins[k]
        if policy == 'jpda':
            for i in range(count):
                masses[k,i] = (beta[i,0], beta[i,1:][labels == i].sum(),
                    beta[i,1:][(labels >= 0) & (labels != i)].sum(),
                    beta[i,1:][labels == -1].sum())
        else:
            if len(event) != count or any(j < 0 or j > len(measurements) for j in event):
                raise RuntimeError('Invalid hard association event')
            assignments[k] = event
            masses[k] = record_hard_mass(event, labels, count)
        for i, track in enumerate(tracks):
            state = track.state_snapshot()
            if not np.all(np.isfinite(state.x)) or not np.all(np.isfinite(state.P)):
                raise RuntimeError('Nonfinite state')
            if len(track.mode_probabilities) != modes:
                raise RuntimeError('Mode layout changed')
            np.testing.assert_allclose(track.mode_probabilities.sum(), 1., atol=1e-10)
            estimates[k,i], covariances[k,i] = state.x[:2], state.P[:2,:2]
            probabilities[k,i] = track.mode_probabilities
            error = float(np.linalg.norm(state.x[:2]-truth[k+1,i,:2]))
            decisions.append(dict(scan=k+1,time_s=float(times[k+1]),track=i,
                selected_detection=(int(event[i]) if policy != 'jpda' else None),
                position_error_m=error, null_mass=float(masses[k,i,0]),
                own_mass=float(masses[k,i,1]), other_mass=float(masses[k,i,2]),
                clutter_mass=float(masses[k,i,3])))
        progress.append(dict(scan=k+1,time_s=float(times[k+1]),scan_seconds=float(durations[k]),
                             retained_hypotheses=int(retained[k]),best_retained_weight=float(best_weights[k])))
        write_json(folder/'status.json',dict(status='running',completed_scans=k+1,total_scans=steps,
                                            last_scan_seconds=float(durations[k])))
        print(f'seed={seed} {policy}: scan {k+1}/{steps} done; {durations[k]:.3f} s',flush=True)
    # Verify the policy did not mutate the canonical input scans.
    after = input_arrays(times,truth,scans,origins,initial_tracks)
    if array_fingerprint(after) != scan_hash:
        raise RuntimeError('Policy modified experiment inputs')
    errors = np.linalg.norm(estimates-truth[1:,:,:2],axis=2)
    squared = errors**2
    summary = dict(seed=seed,policy=policy,scans=steps,targets=count,input_fingerprint=scan_hash,
        overall_rmse_m=float(np.sqrt(squared.mean())),
        rmse_per_target_m=np.sqrt(squared.mean(axis=0)).tolist(),
        mean_position_error_m=float(errors.mean()),maximum_position_error_m=float(errors.max()),
        fraction_target_scans_over_5m=float(np.mean(errors > 5.)),
        first_over_5m_s=[float(times[1:][np.flatnonzero(errors[:,i]>5)[0]])
                        if np.any(errors[:,i]>5) else None for i in range(count)],
        mean_scan_seconds=float(durations.mean()),p95_scan_seconds=float(np.percentile(durations,95)),
        maximum_scan_seconds=float(durations.max()),total_scan_seconds=float(durations.sum()),
        mean_retained_hypotheses=(float(retained.mean()) if policy == 'mht' else None),
        mean_association_mass=dict(zip(('miss','own','other_target','clutter'),masses.mean(axis=(0,1)).tolist())),
        association_interpretation=('soft marginal mass' if policy == 'jpda' else 'hard decision fractions'),
        mht_scope=('exhaustive gated fixed-target HO-MHT; top-K; no N-scan/Murty' if policy == 'mht' else None),
        squared_error_sum=float(squared.sum()),error_sample_count=int(squared.size))
    np.savez_compressed(folder/'results.npz',times=times,truth=truth,estimates=estimates,
        errors=errors,position_covariances=covariances,mode_probabilities=probabilities,
        association_mass=masses,assignments=assignments,scan_seconds=durations,
        retained_hypotheses=retained,best_retained_weight=best_weights)
    write_csv(folder/'decisions.csv',decisions)
    write_csv(folder/'scans.csv',progress)
    write_json(folder/'metrics.json',summary)
    # Completion marker written LAST; interrupted policies restart from scan 1.
    write_json(folder/'status.json',dict(status='complete',completed_scans=steps,total_scans=steps))
    return summary


def plot_seed(seed, folder, policies):
    loaded = {}
    for policy in policies:
        path = folder/policy/'results.npz'
        if path.is_file() and json.loads((folder/policy/'status.json').read_text())['status']=='complete':
            with np.load(path, allow_pickle=False) as z:
                loaded[policy] = {key:z[key].copy() for key in ('times','truth','estimates','errors')}
    if not loaded:
        return
    first = next(iter(loaded.values()))
    count = first['truth'].shape[1]
    figure, axes = plt.subplots(count,2,figsize=(14,3*count),squeeze=False)
    for i in range(count):
        axes[i,0].plot(first['truth'][:,i,0],first['truth'][:,i,1],'k',label='Truth')
        for policy,z in loaded.items():
            axes[i,0].plot(z['estimates'][:,i,0],z['estimates'][:,i,1],'--',label=policy.upper())
            axes[i,1].plot(z['times'][1:],z['errors'][:,i],label=policy.upper())
        outages = getattr(scenario, 'OCCLUSIONS', {})
        intervals = outages.get(i, []) if isinstance(outages, dict) else (outages[i] if i < len(outages) else [])
        for begin, end in intervals:
            axes[i,1].axvspan(begin,end,color='grey',alpha=.15)
        axes[i,0].set(xlabel='World x [m]',ylabel=f'Target {i}: y [m]')
        axes[i,0].set_aspect('equal',adjustable='datalim')
        axes[i,1].set(xlabel='Time [s]',ylabel='Identity-ordered position error [m]')
        for ax in axes[i]:
            ax.grid(alpha=.3); ax.legend(fontsize=8)
    figure.suptitle(f'Seed {seed}: identical scans and native IMM initialization')
    figure.tight_layout(); figure.savefig(folder/'comparison.png',dpi=150); plt.close(figure)


def aggregate(output, args):
    rows = []
    metrics = {}
    for seed in args.seeds:
        for policy in args.policies:
            folder = output/f'seed_{seed}'/policy
            if (folder/'status.json').is_file() and json.loads((folder/'status.json').read_text()).get('status')=='complete':
                item = json.loads((folder/'metrics.json').read_text())
                metrics[seed,policy] = item
                rows.append(dict(seed=seed,policy=policy,scans=item['scans'],
                    rmse_m=item['overall_rmse_m'],max_error_m=item['maximum_position_error_m'],
                    fraction_over_5m=item['fraction_target_scans_over_5m'],
                    mean_scan_seconds=item['mean_scan_seconds'],p95_scan_seconds=item['p95_scan_seconds'],
                    **{f'rmse_target_{i}_m':v for i,v in enumerate(item['rmse_per_target_m'])}))
    write_csv(output/'per_seed_metrics.csv',rows)
    complete = [s for s in args.seeds if all((s,p) in metrics for p in args.policies)]
    summaries = []
    for policy in args.policies:
        items = [metrics[s,policy] for s in complete]
        if not items:
            continue
        values = np.array([x['overall_rmse_m'] for x in items])
        summaries.append(dict(policy=policy,paired_seeds=len(items),
            mean_seed_rmse_m=float(values.mean()),median_seed_rmse_m=float(np.median(values)),
            sample_std_seed_rmse_m=(float(values.std(ddof=1)) if len(items)>1 else None),
            pooled_rmse_m=float(np.sqrt(sum(x['squared_error_sum'] for x in items)/sum(x['error_sample_count'] for x in items))),
            mean_scan_seconds=float(np.mean([x['mean_scan_seconds'] for x in items]))))
    write_csv(output/'aggregate_metrics.csv',summaries)
    paired = []
    if 'mht' in args.policies:
        for seed in complete:
            for baseline in ('gnn','jpda'):
                if baseline in args.policies:
                    a,b = metrics[seed,'mht'],metrics[seed,baseline]
                    if a['input_fingerprint'] != b['input_fingerprint']:
                        raise RuntimeError('Paired results have different inputs')
                    paired.append(dict(seed=seed,baseline=baseline,
                        mht_rmse_m=a['overall_rmse_m'],baseline_rmse_m=b['overall_rmse_m'],
                        mht_minus_baseline_rmse_m=a['overall_rmse_m']-b['overall_rmse_m']))
    write_csv(output/'paired_differences.csv',paired)
    write_json(output/'summary.json',dict(requested_seeds=args.seeds,complete_paired_seeds=complete,
        aggregate=summaries,paired_differences=paired,
        note='Aggregate uses only seeds completed by every requested policy. Negative paired difference favors MHT.'))
    if complete and len(args.policies)>1:
        figure,ax=plt.subplots(figsize=(9,4))
        x=np.arange(len(complete)); width=.8/len(args.policies)
        for j,policy in enumerate(args.policies):
            ax.bar(x-.4+width*(j+.5),[metrics[s,policy]['overall_rmse_m'] for s in complete],width,label=policy.upper())
        ax.set(xticks=x,xticklabels=[str(s) for s in complete],xlabel='Seed',ylabel='Position RMSE [m]')
        ax.legend();ax.grid(axis='y',alpha=.25)
        figure.tight_layout();figure.savefig(output/'rmse_across_seeds.png',dpi=150);plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,3,10,14,15])
    parser.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    parser.add_argument('--max-hypotheses',type=int,default=5)
    parser.add_argument('--max-scans',type=int,default=None,help='Default: complete scenario')
    parser.add_argument('--gate-probability',type=float,default=.99)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--resume',action='store_true',help='Skip completed seed/policy runs in --output')
    args = parser.parse_args()
    if any(s<0 for s in args.seeds) or len(set(args.seeds))!=len(args.seeds):
        parser.error('seeds must be unique nonnegative integers')
    if len(set(args.policies))!=len(args.policies):
        parser.error('policies must be unique')
    if args.max_hypotheses<1 or (args.max_scans is not None and args.max_scans<1):
        parser.error('hypothesis and scan limits must be positive')
    if not 0<args.gate_probability<1:
        parser.error('gate probability must be between zero and one')
    if args.resume and args.output is None:
        parser.error('--resume requires --output')
    output = args.output or Path(__file__).resolve().parent/'imm_mht_multiseed_results'/(
        datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    output = output.resolve()
    config = dict(seeds=args.seeds,policies=args.policies,max_hypotheses=args.max_hypotheses,
        max_scans=args.max_scans,gate_probability=args.gate_probability,
        dt=float(scenario.DT),pd=float(scenario.PD),clutter_intensity=float(scenario.CLUTTER_INTENSITY),
        code_sha256=code_fingerprint(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__)
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            parser.error('output is nonempty; choose a new directory or use --resume')
        manifest=output/'config.json'
        if not manifest.is_file() or json.loads(manifest.read_text()) != config:
            parser.error('resume configuration/code differs; start a separate run')
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'config.json',config)
    write_json(output/'environment.json',dict(platform=platform.platform(),processor=platform.processor()))
    print(f'Results: {output}',flush=True)
    try:
        for seed in args.seeds:
            times,truth,scans,origins,init_state,initial_tracks=prepare_seed(seed,args.max_scans)
            arrays=input_arrays(times,truth,scans,origins,initial_tracks)
            scan_hash=array_fingerprint(arrays)
            folder=output/f'seed_{seed}';folder.mkdir(exist_ok=True)
            metadata=folder/'inputs.json'
            if metadata.is_file() and json.loads(metadata.read_text())['sha256']!=scan_hash:
                raise RuntimeError('Regenerated inputs differ; refusing resume')
            if not (folder/'inputs.npz').exists():
                np.savez_compressed(folder/'inputs.npz',**arrays)
            write_json(metadata,dict(sha256=scan_hash,scans=len(scans),targets=len(initial_tracks),
                labels_are_evaluation_only=True,initial_states_included=True))
            for policy in args.policies:
                policy_folder=folder/policy
                marker=policy_folder/'status.json'
                if args.resume and marker.is_file() and json.loads(marker.read_text()).get('status')=='complete':
                    summary=json.loads((policy_folder/'metrics.json').read_text())
                    if summary['input_fingerprint']!=scan_hash or not (policy_folder/'results.npz').is_file():
                        raise RuntimeError('Completed result is inconsistent')
                    print(f'seed={seed} {policy}: already complete; skipped',flush=True)
                else:
                    summary=run_policy(seed,policy,times,truth,scans,origins,init_state,
                                       initial_tracks,policy_folder,args,scan_hash)
                    print(f"seed={seed} {policy}: RMSE={summary['overall_rmse_m']:.4f} m",flush=True)
                aggregate(output,args)
            plot_seed(seed,folder,args.policies)
    except KeyboardInterrupt:
        aggregate(output,args)
        print(f'\nStopped. Completed seed/policy results are preserved in {output}.',flush=True)
        print('Resume with the same options plus --resume. The interrupted policy restarts at scan 1.',flush=True)
        return 130
    aggregate(output,args)
    print(f'Completed. Results: {output}',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
