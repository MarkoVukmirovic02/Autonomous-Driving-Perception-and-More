"""CARLA-specific preprocessing, clustering and replay (no truth-file access).

State: [forward, left, forward_velocity, left_velocity] in a FIXED radar frame.
Observation: horizontal range, left-positive bearing, receding-positive rate.
Assumes stationary radar and approximately horizontal target-point velocity.
Track reference is the visible cluster centroid, NOT the vehicle actor origin.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from Perception.filters.extended_kalman_filter import ExtendedKalmanFilter
from Perception.filters.unscented_kalman_filter import UnscentedKalmanFilter
from Perception.motion_models.linear.cv import ConstantVelocityModel
from Perception.measurement_models.nonlinear.nonlinear_base import NonlinearMeasurementModel
from Perception.tracking.single_target import SingleTargetTracker
from Perception.tracking.types import Measurement, MeasurementSpaceIdentity

FRAME = 'fixed_stationary_radar_flu'
SENSOR = 'carla_front_radar'
IDENTITY = MeasurementSpaceIdentity('carla_planar_cluster_radar',
    ('horizontal_range_m','left_bearing_rad','receding_horizontal_rate_mps'),3,(1,))

@dataclass
class Config:
    # Provisional centroid-level noise, NOT simulator instrument calibration.
    reflection_position_std: float = 0.0
    range_std: float = 0.8
    bearing_std_deg: float = 1.5
    rate_std: float = 0.3
    process_intensity: float = 0.5
    tangent_velocity_std: float = 3.0
    cluster_distance: float = 2.5
    cluster_rate_distance: float = 0.6
    min_points: int = 2
    max_elevation_deg: float = 10.0
    min_height: float = -0.8
    max_height: float = 1.0
    birth_min_speed: float = 0.6
    birth_max_lateral: float = 3.0
    birth_min_forward: float = 8.0
    birth_max_forward: float = 55.0
    birth_confirm_frames: int = 3
    gate_nis: float = 11.345
    max_coast_s: float = 3.0

    def validate(self):
        if (isinstance(self.reflection_position_std, bool)
                or not np.isfinite(self.reflection_position_std)
                or self.reflection_position_std < 0):
            raise ValueError('reflection_position_std must be finite and nonnegative')
        for key in ('range_std','bearing_std_deg','rate_std','process_intensity',
                    'tangent_velocity_std','cluster_distance','cluster_rate_distance',
                    'max_elevation_deg','birth_min_speed','birth_max_lateral',
                    'gate_nis','max_coast_s'):
            value=getattr(self,key)
            if not np.isfinite(value) or value<=0: raise ValueError(f'{key} must be positive')
        if self.min_points<1 or self.birth_confirm_frames<1: raise ValueError('Invalid count')
        if self.min_height>=self.max_height: raise ValueError('Invalid height interval')
        if self.birth_min_forward>=self.birth_max_forward: raise ValueError('Invalid birth interval')
        if self.max_elevation_deg>=80: raise ValueError('Elevation projection too close to singularity')
        return self

    def R(self):
        return np.diag([self.range_std**2,np.deg2rad(self.bearing_std_deg)**2,self.rate_std**2])

class PlanarRadarModel(NonlinearMeasurementModel):
    name='CARLA planar cluster radar'
    state_dim=4
    measurement_dim=3
    angle_indices=(1,)
    measurement_space_identity=IDENTITY

    def __init__(self,R): self.R=self.validate_covariance(R)
    def measurement_noise(self): return self.R.copy()

    def _predict_measurement(self,x):
        px,py,vx,vy=x
        r=np.hypot(px,py)
        if r<1e-5: raise ValueError('Radar geometry undefined near origin')
        return np.array([r,np.arctan2(py,px),(px*vx+py*vy)/r])

    def jacobian(self,x):
        px,py,vx,vy=self.validate_state(x)
        r=np.hypot(px,py)
        if r<1e-5: raise ValueError('Radar geometry undefined near origin')
        s=px*vx+py*vy
        return self.validate_jacobian(np.array([
            [px/r,py/r,0,0],[-py/r**2,px/r**2,0,0],
            [vx/r-s*px/r**3,vy/r-s*py/r**3,px/r,py/r]]))

@dataclass
class RadarFrame:
    frame: int
    timestamp: float
    # Native input columns: slant range, azimuth, elevation, native Doppler.
    points: np.ndarray

@dataclass
class Candidate:
    index: int
    count: int
    z: np.ndarray
    xy: np.ndarray
    extent: float


def read_csv(path):
    with Path(path).open(newline='') as stream: return list(csv.DictReader(stream))


def resolve_dataset(path):
    path=Path(path).expanduser()
    if (path/'frames.csv').is_file() and (path/'points.csv').is_file(): return path
    choices=sorted(p.parent for p in path.rglob('frames.csv') if (p.parent/'points.csv').is_file())
    if len(choices)!=1: raise ValueError(f'Pass one specific run folder; found {len(choices)} runs')
    return choices[0]


def load_frames(path):
    """Loads observations + metadata only. Never reads ground_truth/scenario."""
    path=resolve_dataset(path)
    metadata=json.loads((path/'metadata.json').read_text())
    if metadata.get('status')!='complete': raise ValueError('Dataset is not marked complete')
    if 'stationary ego' not in metadata.get('scenario','').lower():
        raise ValueError('This baseline requires a declared stationary-ego recording')
    source=read_csv(path/'frames.csv')
    if not source: raise ValueError('No frames')
    ids=[int(r['frame']) for r in source]
    times=np.array([float(r['timestamp_s']) for r in source])
    if len(set(ids))!=len(ids) or not np.all(np.isfinite(times)) or np.any(times<0):
        raise ValueError('Invalid frame IDs or times')
    if np.any(np.diff(times)<=0): raise ValueError('Timestamps must increase')
    lookup={key:i for i,key in enumerate(ids)}
    groups=[[] for _ in ids]
    for row in read_csv(path/'points.csv'):
        key=int(row['frame'])
        if key not in lookup: raise ValueError('Return belongs to an unlisted frame')
        i=lookup[key]
        if abs(float(row['timestamp_s'])-times[i])>1e-5: raise ValueError('Timestamp mismatch')
        p=[float(row[k]) for k in ('range_m','azimuth_rad','elevation_rad','radial_velocity_mps')]
        if not np.all(np.isfinite(p)) or p[0]<0: raise ValueError('Invalid radar return')
        groups[i].append(p)
    frames=[]
    for i,group in enumerate(groups):
        p=np.asarray(group,dtype=float).reshape(-1,4)
        if len(p)!=int(source[i]['point_count']): raise ValueError('Point-count mismatch')
        frames.append(RadarFrame(ids[i],float(times[i]),p))
    if len(frames)!=metadata.get('recorded_frames'): raise ValueError('Metadata frame-count mismatch')
    if sum(len(f.points) for f in frames)!=metadata.get('recorded_points'):
        raise ValueError('Metadata point-count mismatch')
    return path,metadata,frames


def preprocess(points,cfg):
    """Return [x_forward,y_left,horizontal_rate] with explicit planar assumption.
    Native v = cos(elevation)*horizontal_rate for zero vertical relative speed.
    Ground/large-elevation exclusion is a fixed sensor-only ROI, not truth masking.
    """
    if len(points)==0: return np.empty((0,3))
    r,a,e,v=points.T
    height=r*np.sin(e)
    mask=(np.abs(e)<=np.deg2rad(cfg.max_elevation_deg)) & (height>=cfg.min_height) & (height<=cfg.max_height) & (r>.1)
    r,a,e,v=(u[mask] for u in (r,a,e,v))
    horizontal=r*np.cos(e)
    return np.column_stack([horizontal*np.cos(a),-horizontal*np.sin(a),v/np.cos(e)])


def cluster(points,cfg):
    """Spatial-and-Doppler proximity components, NOT DBSCAN or object IDs.
    Connected components can chain/merge; min_points only removes small groups.
    No moving-return threshold: stopped objects remain candidate observations.
    """
    if len(points)==0: return []
    d=points[:,None,:]-points[None,:,:]
    adjacent=((d[:,:,:2]**2).sum(axis=2)<=cfg.cluster_distance**2) & (np.abs(d[:,:,2])<=cfg.cluster_rate_distance)
    seen=np.zeros(len(points),dtype=bool)
    candidates=[]
    for seed in range(len(points)):
        if seen[seed]: continue
        seen[seed]=True
        stack=[seed]; members=[]
        while stack:
            i=stack.pop();members.append(i)
            new=np.flatnonzero(adjacent[i]&~seen)
            seen[new]=True;stack.extend(new.tolist())
        if len(members)<cfg.min_points: continue
        group=points[members]
        xy=np.mean(group[:,:2],axis=0)
        z=np.array([np.linalg.norm(xy),np.arctan2(xy[1],xy[0]),np.median(group[:,2])])
        candidates.append(Candidate(len(candidates),len(group),z,xy,
            float(np.max(np.linalg.norm(group[:,:2]-xy,axis=1)))))
    return candidates


def reflection_adjusted_covariance(z, cfg):
    """Optional isotropic planar reflection-offset uncertainty approximation.

    Linearized range/bearing propagation of sigma^2 I_2. Doppler variance is
    deliberately unchanged for this ablation. This is not an explicit extent
    state, a temporal bias model, or a calibrated full joint radar likelihood.
    """
    covariance = cfg.R()
    sigma = cfg.reflection_position_std
    if sigma == 0:
        return covariance
    radius = float(z[0])
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Positive range required for reflection covariance')
    covariance[0, 0] += sigma**2
    covariance[1, 1] += (sigma / radius)**2
    return covariance


def measurement(candidate,timestamp,cfg):
    return Measurement(candidate.z,reflection_adjusted_covariance(candidate.z,cfg),timestamp,FRAME,IDENTITY,SENSOR)


def initialize(candidate,timestamp,kind,cfg):
    r,b,rate=candidate.z
    c,s=np.cos(b),np.sin(b)
    x=np.array([r*c,r*s,rate*c,rate*s])
    J=np.array([[c,-r*s,0],[s,r*c,0],[0,-rate*s,c],[0,rate*c,s]])
    tangent=np.array([0,0,-s,c])
    P=J@cfg.R()@J.T+cfg.tangent_velocity_std**2*np.outer(tangent,tangent)
    model=PlanarRadarModel(cfg.R())
    motion=ConstantVelocityModel(2,noise_model='white_acceleration',noise_intensity=cfg.process_intensity)
    cls=ExtendedKalmanFilter if kind=='ekf' else UnscentedKalmanFilter
    estimator=cls(x,P,motion_model=motion,measurement_model=model)
    return SingleTargetTracker(estimator,coordinate_frame=FRAME,
        initial_timestamp_s=timestamp,measurement_frame=FRAME,sensor_id=SENSOR)


def replay(frames,kind,cfg):
    """No evaluation data enters this function. Exactly one row per input frame.
    Birth is a 3-frame moving candidate in a declared forward corridor, not a
    stationary-target detector. No truth initialization or oracle associations.
    Track is not silently reborn after loss. Candidate identity remains unproven.
    """
    cfg.validate()
    tracker=None;pending=None;streak=0;last_update=None
    records=[];candidate_rows=[];lost=False
    for f in frames:
        filtered=preprocess(f.points,cfg)
        candidates=cluster(filtered,cfg)
        row={'frame':f.frame,'timestamp_s':f.timestamp,'raw_points':len(f.points),
             'filtered_points':len(filtered),'candidates':len(candidates),
             'status':'waiting_for_moving_birth','selected_candidate':-1,
             'gate_passes':0,'best_prefit_nis':float('nan'),'age_since_update_s':float('nan')}
        for name in ('x_m','y_left_m','vx_mps','vy_left_mps','selected_range_m',
                     'selected_bearing_rad','selected_rate_mps','innovation_range_m',
                     'innovation_bearing_rad','innovation_rate_mps'):
            row[name]=float('nan')
        for a in range(4):
            for b in range(4): row[f'P{a}{b}']=float('nan')
        candidate_log=[]
        for c in candidates:
            item={'frame':f.frame,'timestamp_s':f.timestamp,'candidate':c.index,
                  'count':c.count,'x_m':c.xy[0],'y_left_m':c.xy[1],
                  'range_m':c.z[0],'bearing_rad':c.z[1],'rate_mps':c.z[2],
                  'extent_m':c.extent,'prefit_nis':float('nan'),'selected':False}
            candidate_log.append(item)
        chosen=None;diagnostic=None
        if tracker is None:
            births=[c for c in candidates if abs(c.z[2])>=cfg.birth_min_speed
                    and cfg.birth_min_forward<c.xy[0]<cfg.birth_max_forward
                    and abs(c.xy[1])<cfg.birth_max_lateral]
            if pending is not None and births:
                best=min(births,key=lambda c:np.linalg.norm(c.xy-pending.xy))
                compatible=(np.linalg.norm(best.xy-pending.xy)<cfg.cluster_distance
                            and abs(best.z[2]-pending.z[2])<cfg.cluster_rate_distance)
                streak=streak+1 if compatible else 1
                pending=best
            elif births:
                pending=max(births,key=lambda c:c.count);streak=1
            else: pending=None;streak=0
            if streak>=cfg.birth_confirm_frames:
                chosen=pending
                tracker=initialize(chosen,f.timestamp,kind,cfg)
                last_update=f.timestamp
                row['status']='initialized'  # Consumes birth measurement once.
        else:
            tracker.predict(timestamp_s=f.timestamp)
            if not lost:
                checked=[(tracker.innovation_diagnostics(measurement(c,f.timestamp,cfg)),c) for c in candidates]
                for diag,c in checked: candidate_log[c.index]['prefit_nis']=diag.nis
                passing=[pair for pair in checked if pair[0].nis<=cfg.gate_nis]
                row['gate_passes']=len(passing)
                if checked: row['best_prefit_nis']=min(pair[0].nis for pair in checked)
                if f.timestamp-last_update>cfg.max_coast_s:
                    lost=True;row['status']='lost'
                elif passing:
                    diagnostic,chosen=min(passing,key=lambda pair:pair[0].nis)
                    tracker.update(measurement(chosen,f.timestamp,cfg))
                    last_update=f.timestamp
                    row['status']='updated_ambiguous' if len(passing)>1 else 'updated'
                else: row['status']='coasting'
            else: row['status']='lost'
        if tracker is not None:
            row.update(zip(('x_m','y_left_m','vx_mps','vy_left_mps'),tracker.state))
            P=tracker.covariance
            for a in range(4):
                for b in range(4): row[f'P{a}{b}']=P[a,b]
            row['age_since_update_s']=f.timestamp-last_update
        if chosen is not None:
            row['selected_candidate']=chosen.index
            row.update(zip(('selected_range_m','selected_bearing_rad','selected_rate_mps'),chosen.z))
            candidate_log[chosen.index]['selected']=True
        if diagnostic is not None:
            row.update(zip(('innovation_range_m','innovation_bearing_rad','innovation_rate_mps'),diagnostic.residual))
        records.append(row);candidate_rows.extend(candidate_log)
    return records,candidate_rows
