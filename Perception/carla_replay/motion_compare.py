"""Stationary-radar motion-model comparison using EXISTING filters/models/IMM.
Uses one frozen CV-associated observation sequence for all models. This isolates
estimator changes from differing associations, but inherits CV frontend selection
bias. It is not a model-independent association benchmark or full MTT manager.
"""
import argparse
from .moving_geometry import WORLD_FRAME
from .moving_radar_model import MovingRadarModel
import json
import inspect
import hashlib
from collections import Counter
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .pipeline import (Config,PlanarRadarModel,FRAME,SENSOR,IDENTITY,load_frames,
                       replay,ExtendedKalmanFilter,UnscentedKalmanFilter)
from .run import write_csv,evaluate
from Perception.measurement_models.nonlinear.nonlinear_base import NonlinearMeasurementModel
from Perception.motion_models.linear.cv import ConstantVelocityModel
from Perception.motion_models.linear.ca import ConstantAccelerationModel
from Perception.motion_models.nonlinear.ctrv import CTRVModel
from Perception.motion_models.nonlinear.ctra import CTRAModel
from Perception.tracking.imm import IMM
from Perception.tracking.imm_adapter import make_cv_adapter,make_ca_adapter,make_ctrv_adapter,make_ctra_adapter
from Perception.tracking import state_conversion as conv
from Perception.tracking.single_target import SingleTargetTracker
from Perception.tracking.types import Measurement

MODELS=('CV','CA','CTRV','CTRA','IMM')
MIN_SPEED=0.15
# Provisional engineering parameters; intensities in their native model units.
NOISE={'cv_white_acceleration':.3,'ca_white_jerk':.1,
       'ctrv_speed_diffusion':.3,'turn_rate_diffusion':.01,'ctra_jerk_diffusion':.1}


class NativeRadarModel(NonlinearMeasurementModel):
    name='Native-state planar cluster radar'
    measurement_dim=3;angle_indices=(1,);measurement_space_identity=IDENTITY
    frame_id=FRAME
    def __init__(self,kind,R):
        self.kind=kind;self.state_dim={'CV':4,'CA':6,'CTRV':5,'CTRA':6}[kind]
        self.cart=PlanarRadarModel(R)
    def measurement_noise(self): return self.cart.measurement_noise()
    def cartesian(self,x):
        if self.kind in ('CV','CA'): return x[:4]
        heading=x[3] if self.kind=='CTRV' else x[4]
        return np.array([x[0],x[1],x[2]*np.cos(heading),x[2]*np.sin(heading)])
    def _predict_measurement(self,x): return self.cart.predict_measurement(self.cartesian(x))
    def jacobian(self,x):
        x=self.validate_state(x);D=np.zeros((4,self.state_dim));D[:2,:2]=np.eye(2)
        if self.kind in ('CV','CA'): D[2:4,2:4]=np.eye(2)
        else:
            hidx=3 if self.kind=='CTRV' else 4
            h=x[hidx];v=x[2]
            D[2,2]=np.cos(h);D[3,2]=np.sin(h)
            D[2,hidx]=-v*np.sin(h);D[3,hidx]=v*np.cos(h)
        return self.validate_jacobian(self.cart.jacobian(self.cartesian(x))@D)


def build_adapter(
    model,
    filter_kind,
    common,
    P,
    cfg,
    *,
    geometry=None,
):

    if model=='CV':
        x=conv.common_to_cv_mean(common);nativeP=conv.common_to_cv_covariance(P)
        motion=ConstantVelocityModel(2,noise_model='white_acceleration',noise_intensity=NOISE['cv_white_acceleration'])
    elif model=='CA':
        x=conv.common_to_ca_mean(common);nativeP=conv.common_to_ca_covariance(P)
        motion=ConstantAccelerationModel(2,noise_model='white_jerk',noise_intensity=NOISE['ca_white_jerk'])
    elif model=='CTRV':
        x=conv.common_to_ctrv_mean(common,minimum_speed=MIN_SPEED)
        nativeP=conv.common_to_ctrv_covariance(common,P,minimum_speed=MIN_SPEED)
        motion=CTRVModel(noise_model='continuous_diffusion',speed_noise_intensity=NOISE['ctrv_speed_diffusion'],yaw_rate_noise_intensity=NOISE['turn_rate_diffusion'])
    else:
        x=conv.common_to_ctra_mean(common,minimum_speed=MIN_SPEED)
        nativeP=conv.common_to_ctra_covariance(common,P,minimum_speed=MIN_SPEED)
        motion=CTRAModel(noise_model='continuous_diffusion',jerk_noise_intensity=NOISE['ctra_jerk_diffusion'],yaw_rate_noise_intensity=NOISE['turn_rate_diffusion'])
    cls=ExtendedKalmanFilter if filter_kind=='ekf' else UnscentedKalmanFilter
    observation_model = (
        NativeRadarModel(model, cfg.R())
        if geometry is None
        else MovingRadarModel(model, cfg.R(), geometry)
    )

    raw = cls(
        x,
        nativeP,
        motion_model=motion,
        measurement_model=observation_model,
    )

    kw = {
        "coordinate_frame": FRAME if geometry is None else WORLD_FRAME,
        # Measurements remain in the radar's local coordinate convention.
        "measurement_frame": FRAME,
    }
    if model=='CV': return make_cv_adapter(raw,acceleration_covariance=np.eye(2)*.3**2,**kw)
    if model=='CA': return make_ca_adapter(raw,**kw)
    if model=='CTRV': return make_ctrv_adapter(raw,longitudinal_acceleration_variance=.3**2,minimum_speed=MIN_SPEED,**kw)
    return make_ctra_adapter(raw,minimum_speed=MIN_SPEED,**kw)


def build_estimator(
    model,
    filter_kind,
    common,
    P,
    cfg,
    *,
    geometry=None,
):
    if model != "IMM":
        adapter = build_adapter(
            model,
            filter_kind,
            common,
            P,
            cfg,
            geometry=geometry,
        )
        return adapter.filter, adapter.common_state

    adapters = [
        build_adapter(
            mode,
            filter_kind,
            common,
            P,
            cfg,
            geometry=geometry,
        )
        for mode in MODELS[:-1]
    ]

    # Existing per-step transition model; nominal interval is 0.05 s.
    transition = np.full((4, 4), 0.01 / 3)
    np.fill_diagonal(transition, 0.99)

    bank = IMM(
        adapters,
        np.full(4, 0.25),
        transition,
    )
    return bank, bank.state_snapshot


def frozen_observations(frontend):
    observations={}
    for row in frontend:
        if int(row['selected_candidate'])>=0:
            observations[int(row['frame'])]=np.array([row['selected_range_m'],row['selected_bearing_rad'],row['selected_rate_mps']])
    return observations


def sensor_seed(frames,observations,window=1.5):
    """Sensor-only common initialization. No trajectory/heading truth.
    Fit recent candidate positions, then enforce last observed radial velocity.
    Unobserved acceleration has zero prior mean and finite variance.
    """
    history=[]
    for i,f in enumerate(frames):
        if f.frame not in observations: continue
        z=observations[f.frame];r,b,rr=z
        xy=np.array([r*np.cos(b),r*np.sin(b)])
        history.append((f.timestamp,xy,z))
        history=[h for h in history if f.timestamp-h[0]<=window+.1]
        if len(history)<8 or f.timestamp-history[0][0]<window: continue
        times=np.array([h[0]-f.timestamp for h in history])
        positions=np.array([h[1] for h in history])
        slope=np.linalg.lstsq(np.column_stack([np.ones(len(times)),times]),positions,rcond=None)[0][1]
        radial=np.array([np.cos(b),np.sin(b)])
        velocity=slope+(rr-radial@slope)*radial
        if np.linalg.norm(velocity)<.35: continue
        common=np.r_[xy,velocity,0.,0.]
        J=np.array([[np.cos(b),-r*np.sin(b)],[np.sin(b),r*np.cos(b)]])
        P=np.zeros((6,6));P[:2,:2]=J@np.diag([.8**2,np.deg2rad(1.5)**2])@J.T
        P[2:4,2:4]=np.eye(2)*.6**2
        P[4:,4:]=np.eye(2)*.3**2
        return i,common,P
    raise RuntimeError('No reliable moving sensor-only seed. Inspect frozen frontend observations; no truth fallback was used.')


def run_model(frames,observations,seed,model,filter_kind,cfg):
    start,common,P=seed
    estimator,snapshot=build_estimator(model,filter_kind,common,P,cfg)
    tracker=SingleTargetTracker(estimator,coordinate_frame=FRAME,measurement_frame=FRAME,
                               sensor_id=SENSOR,initial_timestamp_s=frames[start].timestamp)
    rows=[]
    last_update=frames[start].timestamp
    for i,f in enumerate(frames):
        row={'frame':f.frame,'timestamp_s':f.timestamp,'status':'waiting_for_moving_birth',
             'x_m':np.nan,'y_left_m':np.nan,'vx_mps':np.nan,'vy_left_mps':np.nan,
             'pred_x_m':np.nan,'pred_y_left_m':np.nan,'pred_vx_mps':np.nan,'pred_vy_left_mps':np.nan,
             'prefit_nis':np.nan,'prefit_range_residual_m':np.nan,'prefit_bearing_residual_rad':np.nan,
             'prefit_rate_residual_mps':np.nan,'age_since_update_s':np.nan}
        row.update({f'P{a}{b}':np.nan for a in range(4) for b in range(4)})
        row.update({'mode_'+m:np.nan for m in MODELS[:-1]})
        if i<start: rows.append(row);continue
        if i==start: row['status']='initialized'
        else:
            tracker.predict(timestamp_s=f.timestamp)
            prior=snapshot()
            row.update(zip(('pred_x_m','pred_y_left_m','pred_vx_mps','pred_vy_left_mps'),prior.x[:4]))
            if f.frame in observations:
                z=observations[f.frame]
                measurement=Measurement(z,cfg.R(),f.timestamp,FRAME,IDENTITY,SENSOR)
                diag=tracker.innovation_diagnostics(measurement)
                row['prefit_nis']=diag.nis
                row.update(zip(('prefit_range_residual_m','prefit_bearing_residual_rad','prefit_rate_residual_mps'),diag.residual))
                # No per-model association/rejection: every model consumes the SAME frozen observations.
                tracker.update(measurement);last_update=f.timestamp;row['status']='updated'
            else: row['status']='coasting'
        state=snapshot()
        row.update(zip(('x_m','y_left_m','vx_mps','vy_left_mps'),state.x[:4]))
        for a in range(4):
            for b in range(4):row[f'P{a}{b}']=state.P[a,b]
        row['age_since_update_s']=f.timestamp-last_update
        if row['age_since_update_s']>cfg.max_coast_s:row['status']='lost'
        if model=='IMM':row.update(zip(('mode_'+m for m in MODELS[:-1]),estimator.mode_probabilities))
        rows.append(row)
    return rows


def comparison_plot(results,frames,output,truth=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(14,12));t=np.array([f.timestamp for f in frames]);t-=t[0]
    for label,rows in results.items():
        axes[0,0].plot([r['x_m'] for r in rows],[r['y_left_m'] for r in rows],label=label,alpha=.8)
        for ax,key in zip((axes[0,1],axes[1,0],axes[1,1]),('vx_mps','vy_left_mps','prefit_nis')):
            ax.plot(t,[r[key] for r in rows],label=label,alpha=.7)
        if label.startswith('IMM'):
            for m in MODELS[:-1]:axes[2,0].plot(t,[r['mode_'+m] for r in rows],label=label+' '+m)
    if truth:
        rows=truth
        axes[0,0].plot([r['truth_x_m'] for r in rows],[r['truth_y_left_m'] for r in rows],'k--',label='Actor-origin truth (different reference)')
        axes[0,1].plot(t,[r['truth_vx_fd_mps'] for r in rows],'k--')
        axes[1,0].plot(t,[r['truth_vy_left_fd_mps'] for r in rows],'k--')
    axes[0,0].set(xlabel='Forward x [m]',ylabel='Left y [m]',title='Cluster-reference trajectories');axes[0,0].axis('equal')
    axes[0,1].set(xlabel='Time [s]',ylabel='Forward velocity [m/s]')
    axes[1,0].set(xlabel='Time [s]',ylabel='Left velocity [m/s]')
    axes[1,1].set(xlabel='Time [s]',ylabel='Pre-fit NIS (selected data; not consistency proof)')
    axes[2,0].set(xlabel='Time [s]',ylabel='IMM mode probabilities',ylim=(0,1))
    axes[2,1].axis('off');axes[2,1].text(0,.95,
        'Same frozen CV-associated measurements for all models.\n'
        'This inherits CV frontend selection bias.\n\n'
        'No per-model observation rejection.\n'
        'Noise values and priors are provisional.\n'
        'No ranking claim from one recording.\n\n'
        'Truth is read only after all tracking runs finish.\n'
        'Actor-origin error includes changing visible-surface offsets.',va='top',fontsize=11)
    for ax in axes.flat[:5]:ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.suptitle('Motion-model comparison: shared frontend; fixed stationary radar')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset');parser.add_argument('--filter',choices=('ekf','ukf','both'),default='ekf')
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--output',type=Path,default=Path('results/carla_motion_compare'))
    parser.add_argument('--evaluate',action='store_true');parser.add_argument('--no-plot',action='store_true')
    args=parser.parse_args()
    cfg=Config(birth_min_speed=.3,birth_max_lateral=110,birth_min_forward=1,
               birth_max_forward=120,max_coast_s=3).validate()
    dataset,metadata,frames=load_frames(args.dataset)
    if 'IMM' in args.models and not np.allclose(np.diff([f.timestamp for f in frames]),.05,rtol=0,atol=1e-5):
        raise ValueError('The configured IMM transition matrix assumes 20 Hz; configure its time dependence before using another cadence')
    output=args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');output.mkdir(parents=True)
    print('Building shared sensor-only candidate/association sequence...',flush=True)
    frontend,candidates=replay(frames,'ekf',cfg)
    write_csv(output/'shared_frontend_tracks.csv',frontend);write_csv(output/'candidates.csv',candidates)
    observations=frozen_observations(frontend)
    seed=sensor_seed(frames,observations)
    print('Common initialization at index',seed[0],'; elapsed',frames[seed[0]].timestamp-frames[0].timestamp,'s',flush=True)
    (output/'config.json').write_text(json.dumps({'frontend':asdict(cfg),'process_noise':NOISE,
        'initialization':'1.5 s least-squares sensor candidate tracklet + last radial velocity',
        'initial_common_mean':seed[1].tolist(),'initial_common_covariance':seed[2].tolist(),
        'imm_transition_diagonal_per_step':.99,'imm_minimum_speed':MIN_SPEED,
        'dataset_metadata':metadata,'models':args.models,'filter':args.filter,
        'source_sha256':{str(Path(inspect.getfile(cls))):hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
                         for cls in (ExtendedKalmanFilter,UnscentedKalmanFilter,ConstantVelocityModel,ConstantAccelerationModel,CTRVModel,CTRAModel,IMM,SingleTargetTracker)},
        'comparison_policy':'Frozen CV-associated observations shared across all models; no per-model gate or truth association. Not association-independent.'},indent=2)+'\n')
    results={};summary={'shared_frontend':{'statuses':dict(Counter(r['status'] for r in frontend)),
        'selected_observation_frames':len(observations),'common_initialization_index':seed[0],
        'note':'CV-associated selection is frozen for every model. Model update counts are not independent association successes.'}}
    kinds=('ekf','ukf') if args.filter=='both' else (args.filter,)
    for kind in kinds:
        for model in args.models:
            label=model+'_'+kind;folder=output/label;folder.mkdir()
            print('Running',label,flush=True)
            try:
                rows=run_model(frames,observations,seed,model,kind,cfg)
                results[label]=rows;write_csv(folder/'tracks.csv',rows)
                summary[label]={'status':'complete','lifecycle_counts':dict(Counter(r['status'] for r in rows))}
            except Exception as exc:
                summary[label]={'status':'failed','error':f'{type(exc).__name__}: {exc}'}
                print(label,'FAILED:',summary[label]['error'],flush=True)
            (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    # Tracking has finished for EVERY model before truth is read.
    truth=None
    for label,rows in results.items():
        folder=output/label
        if args.evaluate:
            truth,metrics=evaluate(dataset,rows,folder)
            summary[label]['evaluation']=metrics
        valid=[r for r in rows if np.isfinite(r['prefit_rate_residual_mps'])]
        if valid:
            summary[label]['selected_observation_rate_residual_rmse_mps']=float(np.sqrt(np.mean([r['prefit_rate_residual_mps']**2 for r in valid])))
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if results and not args.no_plot:comparison_plot(results,frames,output,truth)
    print(json.dumps(summary,indent=2));print('Saved:',output)
    if not results:raise RuntimeError('All requested models failed; inspect summary.json')

if __name__=='__main__':main()
