"""Run with: python -m Perception.carla_replay.run DATASET --filter ekf --evaluate"""
import argparse
import csv
import hashlib
import inspect
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .pipeline import (Config,load_frames,replay,read_csv,ExtendedKalmanFilter,
                       UnscentedKalmanFilter,ConstantVelocityModel,SingleTargetTracker)


def write_csv(path,rows):
    if not rows:
        path.write_text('')
        return
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def evaluate(dataset,records,output):
    """Called AFTER replay finishes. Evaluates actor-origin discrepancy only.
    Numerical derivatives of radar-frame truth positions are diagnostic velocity
    references. They are not supplied to initialization/association/filtering.
    """
    truth=read_csv(dataset/'ground_truth.csv')
    by_frame={int(row['frame']):row for row in truth}
    if len(by_frame)!=len(truth): raise ValueError('Duplicate truth frames')
    if len(truth)<3: raise ValueError('Insufficient truth for velocity differences')
    ordered=[by_frame[int(r['frame'])] for r in records]
    times=np.array([float(r['timestamp_s']) for r in ordered])
    if not np.allclose(times,[r['timestamp_s'] for r in records],atol=1e-5,rtol=0):
        raise ValueError('Truth timestamps do not match observations')
    radar_positions=np.array([[float(r['radar_'+a+'_m']) for a in ('x','y','z')] for r in ordered])
    radar_angles=np.array([[float(r['radar_'+a+'_deg']) for a in ('roll','pitch','yaw')] for r in ordered])
    angle_delta=(radar_angles-radar_angles[0]+180)%360-180
    stationary=(np.max(np.linalg.norm(radar_positions-radar_positions[0],axis=1))<.1
                and np.max(np.abs(angle_delta))<.2)
    # Fixed sensor-frame ground-truth actor origin; handedness reflection only.
    xy=np.array([[float(r['target_rx_m']),-float(r['target_ry_m'])] for r in ordered])
    velocity=np.gradient(xy,times,axis=0,edge_order=2)
    evaluations=[]
    for i,row in enumerate(records):
        e={'frame':row['frame'],'timestamp_s':row['timestamp_s'],'status':row['status'],
           'truth_x_m':xy[i,0],'truth_y_left_m':xy[i,1],
           'truth_vx_fd_mps':velocity[i,0],'truth_vy_left_fd_mps':velocity[i,1],
           'x_error_to_actor_m':row['x_m']-xy[i,0],
           'y_error_to_actor_m':row['y_left_m']-xy[i,1],
           'vx_error_to_actor_fd_mps':row['vx_mps']-velocity[i,0],
           'vy_error_to_actor_fd_mps':row['vy_left_mps']-velocity[i,1]}
        evaluations.append(e)
    write_csv(output/'evaluation.csv',evaluations)
    matched=[r for r in evaluations if r['status'] not in ('waiting_for_moving_birth','lost')]
    metrics={'reference':'actor origin; tracker reference is visible-surface cluster centroid',
             'velocity_reference':'numerical derivative of truth relative position',
             'stationary_radar_check_passed':bool(stationary),
             'evaluated_not_lost_frames':len(matched),
             'warning':'Includes surface/reference offset and association errors. Not calibrated center-tracking accuracy; no NEES claim.'}
    if matched:
        ep=np.array([[r['x_error_to_actor_m'],r['y_error_to_actor_m']] for r in matched])
        ev=np.array([[r['vx_error_to_actor_fd_mps'],r['vy_error_to_actor_fd_mps']] for r in matched])
        metrics.update(actor_origin_position_discrepancy_rmse_m=float(np.sqrt(np.mean(np.sum(ep*ep,axis=1)))),
                       actor_origin_velocity_discrepancy_rmse_mps=float(np.sqrt(np.mean(np.sum(ev*ev,axis=1)))))
    if not stationary:
        metrics['warning']+=' Radar moved: stationary-radar baseline is outside its assumptions.'
    return evaluations,metrics


def plot(records,output,evaluation=None,gate=11.345):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=np.array([r['timestamp_s'] for r in records]);t-=t[0]
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for ax,key,label,truth_key in zip(axes.flat[:4],
        ('x_m','y_left_m','vx_mps','vy_left_mps'),
        ('Forward position [m]','Left position [m]','Forward velocity [m/s]','Left velocity [m/s]'),
        ('truth_x_m','truth_y_left_m','truth_vx_fd_mps','truth_vy_left_fd_mps')):
        ax.plot(t,[r[key] for r in records],label='Cluster-reference estimate')
        if evaluation is not None:
            ax.plot(t,[r[truth_key] for r in evaluation],'--',label='Actor-origin truth (different reference)')
        ax.set_ylabel(label);ax.grid(alpha=.3);ax.legend(fontsize=8)
    axes[2,0].plot(t,[r['best_prefit_nis'] for r in records],label='Best candidate NIS')
    axes[2,0].axhline(gate,ls=':',color='gray',label='Configured gate')
    axes[2,0].set_ylabel('Best pre-fit candidate NIS');axes[2,0].legend(fontsize=8)
    axes[2,1].plot(t,[r['candidates'] for r in records],label='Candidates')
    axes[2,1].plot(t,[r['gate_passes'] for r in records],label='Candidates in gate')
    axes[2,1].set_ylabel('Count');axes[2,1].legend(fontsize=8)
    for ax in axes[-1]: ax.set_xlabel('Time from first frame [s]');ax.grid(alpha=.3)
    fig.suptitle('CARLA single-target baseline — heuristic clustering/noise; identity not guaranteed')
    fig.tight_layout();fig.savefig(output/'replay.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--filter',choices=['ekf','ukf'],default='ekf')
    parser.add_argument('--output',type=Path,default=Path('results/carla_replay'))
    parser.add_argument('--evaluate',action='store_true',help='Read truth only AFTER tracking')
    parser.add_argument('--no-plot',action='store_true')
    parser.add_argument('--min-points',type=int,default=2)
    parser.add_argument('--cluster-distance',type=float,default=2.5)
    parser.add_argument('--max-coast',type=float,default=3)
    args=parser.parse_args()
    cfg=Config(min_points=args.min_points,cluster_distance=args.cluster_distance,max_coast_s=args.max_coast).validate()
    dataset,metadata,frames=load_frames(args.dataset)
    print('Dataset:',dataset,'\nFilter:',args.filter,'\nFrames:',len(frames),flush=True)
    records,candidates=replay(frames,args.filter,cfg)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output=args.output/(args.filter+'_'+stamp);output.mkdir(parents=True)
    write_csv(output/'tracks.csv',records);write_csv(output/'candidates.csv',candidates)
    sources={}
    for cls in (ExtendedKalmanFilter,UnscentedKalmanFilter,ConstantVelocityModel,SingleTargetTracker):
        path=Path(inspect.getfile(cls));sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'config.json').write_text(json.dumps({'config':asdict(cfg),'filter':args.filter,
        'dataset':str(dataset.resolve()),'source_sha256':sources,
        'radar_preprocessing':'native FRU to FLU; horizontal range and Doppler / cos(elevation); zero vertical velocity approximation',
        'birth':'moving forward-corridor candidate, confirmed over consecutive frames; no stationary birth',
        'association':'minimum NIS within gate; NOT JPDA; no guaranteed target identity',
        'track_reference':'visible cluster centroid, not actor center',
        'R':'provisional per-cluster diagonal covariance; not divided by return count',
        'metadata':metadata},indent=2)+'\n')
    counts=dict(Counter(r['status'] for r in records))
    summary={'frames':len(records),'candidate_count':len(candidates),'statuses':counts,
             'initialized':any(r['status']=='initialized' for r in records),
             'warning':'One stationary-radar, approximately planar, single-track baseline. No ground-truth association, no calibrated consistency claims.'}
    evaluation=None
    if args.evaluate:
        evaluation,summary['evaluation']=evaluate(dataset,records,output)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not args.no_plot: plot(records,output,evaluation,cfg.gate_nis)
    print(json.dumps(summary,indent=2));print('Saved:',output)
    if not summary['initialized']:
        print('No track initialized. Inspect candidates; do not use truth to force associations.')

if __name__=='__main__': main()
