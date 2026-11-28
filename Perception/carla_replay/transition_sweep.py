"""Symmetric IMM transition sensitivity; fixed original Q/R and observations."""
import argparse,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import Perception
from .motion_compare import build_adapter,MODELS,NOISE,MIN_SPEED
from .pipeline import Config,FRAME,SENSOR,IDENTITY
from .run import read_csv,write_csv,evaluate
from Perception.tracking.imm import IMM
from Perception.tracking.single_target import SingleTargetTracker
from Perception.tracking.types import Measurement

DEFAULT_P=(.85,.90,.95,.98,.99,.995)

def transition_matrix(p):
 p=float(p)
 if not np.isfinite(p) or not 0<=p<1:raise ValueError('Stay probability must be finite in [0,1)')
 A=np.full((4,4),(1-p)/3);np.fill_diagonal(A,p);return A

def expected_dwell(p,dt=.05):
 transition_matrix(p)
 if not np.isfinite(dt) or dt<=0:raise ValueError('Invalid timestep')
 return dt/(1-p)

def build_bank(kind,common,P,cfg,p):
 adapters=[build_adapter(m,kind,common,P,cfg) for m in MODELS[:-1]]
 bank=IMM(adapters,np.full(4,.25),transition_matrix(p));return bank,bank.state_snapshot
def run_imm(frames,observations,seed,filter_kind,cfg,stay_probability):
    model="IMM"
    start,common,P=seed
    estimator,snapshot=build_bank(filter_kind,common,P,cfg,stay_probability)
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

def inputs(folder,c):
 root=Path(Perception.__file__).resolve().parent.parent
 for original,digest in c['source_sha256'].items():
  rel=original[original.index('Perception/'):]
  if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Source differs: '+rel)
 if c['process_noise']!=NOISE or c.get('imm_minimum_speed')!=MIN_SPEED:raise ValueError('Q or speed convention differs')
 if not np.isclose(c['imm_transition_diagonal_per_step'],.99):raise ValueError('Expected original p=0.99 baseline')
 if 'measurement_R_override' in c:raise ValueError('Use original motion_compare result, not experimental R output')
 front=read_csv(folder/'shared_frontend_tracks.csv');frames=[SimpleNamespace(frame=int(r['frame']),timestamp=float(r['timestamp_s'])) for r in front]
 if len(frames)<3 or len(set(f.frame for f in frames))!=len(frames) or not np.allclose(np.diff([f.timestamp for f in frames]),.05,rtol=0,atol=1e-5):raise ValueError('Need unique regular 20-Hz frames')
 saved=read_csv(folder/'IMM_ekf/tracks.csv');start=next(i for i,r in enumerate(saved) if r['status']=='initialized')
 if [int(r['frame']) for r in saved]!=[f.frame for f in frames] or not np.allclose([float(r['timestamp_s']) for r in saved],[f.timestamp for f in frames],atol=1e-5,rtol=0):raise ValueError('Seed alignment mismatch')
 seed=(start,np.array(c['initial_common_mean']),np.array(c['initial_common_covariance']))
 obs={int(r['frame']):np.array([float(r[k]) for k in ('selected_range_m','selected_bearing_rad','selected_rate_mps')]) for r in front if int(r['selected_candidate'])>=0}
 if not all(np.isfinite(z).all() for z in obs.values()):raise ValueError('Nonfinite observations')
 return frames,obs,seed

def tag(p):return 'p_'+format(p,'.9g').replace('.','p')

def run_one(p,frames,obs,seed,c,output):
 print('Running p=',p,'prior dwell=',expected_dwell(p),'s',flush=True);cfg=Config(**c['frontend']).validate();rows=run_imm(frames,obs,seed,'ekf',cfg,p);folder=output/tag(p);folder.mkdir();write_csv(folder/'tracks.csv',rows);return p

def numeric(rows):return [{k:v if k=='status' else int(v) if k=='frame' else float(v) for k,v in r.items()} for r in rows]

def subsets(t,scenario,phase_report):
 d={'overall':np.arange(len(t))};steady=[];transitions=[];definitions={}
 for p in phase_report:
  a,b=p['evaluation_window_s'];ix=np.flatnonzero((t>=a)&(t<b));d['steady_'+p['phase']]=ix;steady.extend(ix.tolist())
 d['steady_combined']=np.array(sorted(set(steady)),dtype=int)
 names=list(dict.fromkeys(r['phase'] for r in scenario if r['phase'].startswith('transition')))
 for name in names:
  active=np.array([r['phase']==name for r in scenario]);ix=np.flatnonzero(active);d[name]=ix
  # End-of-step timestamps: expand three seconds beyond the last ramp sample.
  a=float(t[ix[0]]);b=float(t[ix[-1]]+3.0+np.median(np.diff(t)));neighborhood=np.flatnonzero((t>=a)&(t<b));d[name+'_plus_3s']=neighborhood;transitions.extend(neighborhood.tolist());definitions[name+'_plus_3s']=[a,b]
 d['transition_plus_settling_combined']=np.array(sorted(set(transitions)),dtype=int)
 return d,definitions

def metrics(rows,ev,ix):
 valid=[rows[i] for i in ix if np.isfinite(rows[i]['prefit_nis'])];matched=[ev[i] for i in ix if rows[i]['status'] not in ('waiting_for_moving_birth','lost')]
 result=dict(prefit_frames=len(valid),evaluated_frames=len(matched))
 for key,columns in [('actor_origin_position_discrepancy_rmse_m',('x_error_to_actor_m','y_error_to_actor_m')),('actor_origin_velocity_discrepancy_rmse_mps',('vx_error_to_actor_fd_mps','vy_error_to_actor_fd_mps'))]:result[key]=float(np.sqrt(np.mean([sum(float(r[c])**2 for c in columns) for r in matched]))) if matched else None
 result['mean_nis']=float(np.mean([r['prefit_nis'] for r in valid])) if valid else None
 result['prefit_doppler_rmse_mps']=float(np.sqrt(np.mean([r['prefit_rate_residual_mps']**2 for r in valid]))) if valid else None
 for m in MODELS[:-1]:
  a=[rows[i]['mode_'+m] for i in ix if np.isfinite(rows[i]['mode_'+m])];result['mean_mode_'+m]=float(np.mean(a)) if a else None
 return result

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('result',type=Path);ap.add_argument('--evaluate-dataset',type=Path,required=True);ap.add_argument('--stay-probabilities',type=float,nargs='+',default=list(DEFAULT_P));ap.add_argument('--jobs',type=int,default=1);ap.add_argument('--output',type=Path,default=Path('results/imm_transition_sweep'));args=ap.parse_args();ps=sorted(set(args.stay_probabilities))
 for p in ps:transition_matrix(p)
 if .99 not in ps:ap.error('Include p=0.99 for baseline verification')
 if not 1<=args.jobs<=6:ap.error('--jobs must be 1 to 6')
 if len(set(tag(p) for p in ps))!=len(ps):ap.error('Probabilities too close for distinct output labels')
 c=json.loads((args.result/'config.json').read_text());frames,obs,seed=inputs(args.result,c);out=args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True)
 protocol=dict(matrices={tag(p):transition_matrix(p).tolist() for p in ps},stay_probabilities=ps,prior_dwell_seconds={tag(p):expected_dwell(p) for p in ps},time_step_s=.05,Q=NOISE,R=Config(**c['frontend']).R().tolist(),Q_changed=False,R_changed=False,seed_changed=False,association_changed=False,initial_probabilities=[.25]*4,truth_used_during_inference=False,independent_validation=False,source_result=str(args.result),config_sha256=hashlib.sha256((args.result/'config.json').read_bytes()).hexdigest(),frozen_frontend_sha256=hashlib.sha256((args.result/'shared_frontend_tracks.csv').read_bytes()).hexdigest(),warning='Same-run sensitivity; surface/actor-origin mismatch retained. A symmetric matrix changes both persistence and state/covariance mixing. Phase labels are not unique model truth.')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
 if args.jobs==1:
  for p in ps:run_one(p,frames,obs,seed,c,out)
 else:
  from concurrent.futures import ProcessPoolExecutor,as_completed
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
   futures=[pool.submit(run_one,p,frames,obs,seed,c,out) for p in ps]
   for f in as_completed(futures):print('Completed p=',f.result(),flush=True)
 print('All inference finished. Reading truth and scenario labels for evaluation only.',flush=True)
 truth=read_csv(args.evaluate_dataset/'ground_truth.csv');scenario=read_csv(args.evaluate_dataset/'scenario.csv');by={int(r['frame']):r for r in truth};sc={int(r['frame']):r for r in scenario}
 if len(by)!=len(truth) or len(sc)!=len(scenario) or set(by)!=set(f.frame for f in frames) or set(sc)!=set(by):raise ValueError('Evaluation frame mismatch')
 tr=[by[f.frame] for f in frames];scenario=[sc[f.frame] for f in frames]
 for rr in (tr,scenario):
  if not np.allclose([float(r['timestamp_s']) for r in rr],[f.timestamp for f in frames],atol=1e-5,rtol=0):raise ValueError('Evaluation time mismatch')
 t=np.array([float(r['elapsed_s']) for r in tr]);phases=json.loads((args.evaluate_dataset/'regime_report.json').read_text())['phases'];windows,definitions=subsets(t,scenario,phases);(out/'evaluation_windows.json').write_text(json.dumps(definitions,indent=2));table=[];all_rows={}
 for p in ps:
  folder=out/tag(p);rows=numeric(read_csv(folder/'tracks.csv'));ev,reference=evaluate(args.evaluate_dataset,rows,folder)
  if not reference['stationary_radar_check_passed']:raise ValueError('Stationary radar required')
  all_rows[tag(p)]=rows
  for subset,ix in windows.items():table.append(dict(estimator='IMM',stay_probability=p,prior_dwell_s=expected_dwell(p),subset=subset,**metrics(rows,ev,ix)))
 # Standalone filters are fixed references, never rerun or retuned.
 for model in MODELS[:-1]:
  rows=numeric(read_csv(args.result/(model+'_ekf')/'tracks.csv'))
  if [r['frame'] for r in rows]!=[f.frame for f in frames]:raise ValueError('Standalone reference frame mismatch')
  folder=out/'standalone_references'/model;folder.mkdir(parents=True);ev,_=evaluate(args.evaluate_dataset,rows,folder)
  for subset,ix in windows.items():table.append(dict(estimator=model,stay_probability=None,prior_dwell_s=None,subset=subset,**metrics(rows,ev,ix)))
 baseline=all_rows[tag(.99)];old=read_csv(args.result/'IMM_ekf/tracks.csv');regression={}
 for key in ('x_m','y_left_m','vx_mps','vy_left_mps','prefit_nis','mode_CV','mode_CA','mode_CTRV','mode_CTRA'):
  a=np.array([r[key] for r in baseline]);b=np.array([float(r[key]) for r in old]);np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9,equal_nan=True);regression[key]=float(np.nanmax(abs(a-b)))
 (out/'baseline_regression.json').write_text(json.dumps(regression,indent=2));write_csv(out/'comparison.csv',table)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(14,5));xx=np.arange(len(ps));labels=[f'{p:g}\n{expected_dwell(p):.2f}s' for p in ps]
 for ax,key,title in zip(axes,('actor_origin_velocity_discrepancy_rmse_mps','actor_origin_position_discrepancy_rmse_m'),('Velocity discrepancy [m/s]','Position discrepancy [m]')):
  for subset in ('overall','steady_combined','transition_plus_settling_combined'):
   yy=[next(r[key] for r in table if r['estimator']=='IMM' and r['stay_probability']==p and r['subset']==subset) for p in ps];ax.plot(xx,yy,'.-',label=subset)
  best=min(next(r[key] for r in table if r['estimator']==m and r['subset']=='overall') for m in MODELS[:-1]);ax.axhline(best,ls='--',color='gray',label='Best fixed standalone overall')
  ax.set(xticks=xx,xticklabels=labels,xlabel='Stay probability / prior expected dwell',ylabel=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
 fig.suptitle('IMM transition sensitivity — original Q/R, frozen observations; reference mismatch retained');fig.tight_layout();fig.savefig(out/'comparison.png',dpi=140);plt.close(fig)
 fig,axes=plt.subplots(int(np.ceil(len(ps)/2)),2,figsize=(13,3.2*np.ceil(len(ps)/2)),sharex=True,sharey=True,squeeze=False)
 for ax,p in zip(axes.flat,ps):
  for m in MODELS[:-1]:ax.plot(t,[r['mode_'+m] for r in all_rows[tag(p)]],label=m)
  for a,b in definitions.values():ax.axvspan(a,b,color='gray',alpha=.08)
  ax.set(title=f'p={p:g}, prior dwell={expected_dwell(p):.2f}s',ylim=(0,1),xlabel='Elapsed time [s]',ylabel='Mode probability');ax.grid(alpha=.2)
 for ax in list(axes.flat)[len(ps):]:ax.set_visible(False)
 axes.flat[0].legend();fig.suptitle('Symmetric persistence sweep; gray = command transition plus 3 seconds');fig.tight_layout();fig.savefig(out/'mode_probabilities.png',dpi=140);plt.close(fig)
 print(json.dumps([r for r in table if r['subset']=='overall'],indent=2));print('Saved:',out,flush=True)
if __name__=='__main__':main()
