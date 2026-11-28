"""Controlled R ablations with frozen observations, initialization and Q.
Run as python3 -m Perception.carla_replay.r_calibration.ablate --help.
"""
import argparse,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import Perception
from ..pipeline import Config
from ..motion_compare import run_model,MODELS,NOISE
from ..run import write_csv,evaluate
from .assess import read
from .replay import CovarianceConfig,load_candidate


def variants(baseline,candidate):
 baseline=CovarianceConfig().set_covariance(baseline).R()
 candidate=CovarianceConfig().set_covariance(candidate).R()
 if not np.allclose(baseline,np.diag(np.diag(baseline)),atol=1e-14,rtol=0):
  raise ValueError('Single-channel protocol requires a diagonal baseline')
 out={'baseline':baseline}
 for j,name in enumerate(('range_only','bearing_only','doppler_only')):
  R=baseline.copy();R[j,j]=candidate[j,j];out[name]=R
 out['all_diagonal']=np.diag(np.diag(candidate));out['full_candidate']=candidate.copy()
 return out


def check_source(c):
 root=Path(Perception.__file__).resolve().parent.parent
 for original,digest in c['source_sha256'].items():
  rel=original[original.index('Perception/'):]
  if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Source differs from baseline: '+rel)
 if c['process_noise']!=NOISE:raise ValueError('Q configuration differs from saved baseline')
 if 'measurement_R_override' in c:raise ValueError('Pass the original motion_compare baseline folder, not sensitivity output')


def inference_inputs(folder,c):
 front=read(folder/'shared_frontend_tracks.csv')
 frames=[SimpleNamespace(frame=int(r['frame']),timestamp=float(r['timestamp_s'])) for r in front]
 if len(frames)<3 or len(set(f.frame for f in frames))!=len(frames):raise ValueError('Need unique frame IDs')
 if not np.allclose(np.diff([f.timestamp for f in frames]),.05,atol=1e-5,rtol=0):raise ValueError('Need regular 20 Hz frames')
 seed_paths=sorted(folder.glob('*/tracks.csv'))
 if not seed_paths:raise ValueError('Missing saved initialization')
 old=read(seed_paths[0]);start=next(i for i,r in enumerate(old) if r['status']=='initialized')
 if [int(r['frame']) for r in old]!=[f.frame for f in frames] or not np.allclose([float(r['timestamp_s']) for r in old],[f.timestamp for f in frames],atol=1e-5,rtol=0):raise ValueError('Seed frame/time mismatch')
 seed=(start,np.array(c['initial_common_mean']),np.array(c['initial_common_covariance']))
 obs={int(r['frame']):np.array([float(r[k]) for k in ('selected_range_m','selected_bearing_rad','selected_rate_mps')]) for r in front if int(r['selected_candidate'])>=0}
 if not all(np.isfinite(z).all() for z in obs.values()):raise ValueError('Nonfinite observation')
 return frames,obs,seed


def metric(rows,evaluation,indices):
 rr=[rows[i] for i in indices if np.isfinite(float(rows[i]['prefit_nis']))]
 ee=[evaluation[i] for i in indices if rows[i]['status'] not in ('waiting_for_moving_birth','lost')]
 out={'prefit_frames':len(rr),'evaluated_not_lost_frames':len(ee)}
 for k,key in [('range','prefit_range_residual_m'),('bearing','prefit_bearing_residual_rad'),('doppler','prefit_rate_residual_mps')]:
  out['prefit_'+k+'_rmse']=float(np.sqrt(np.mean([float(r[key])**2 for r in rr]))) if rr else None
 out['mean_nis']=float(np.mean([float(r['prefit_nis']) for r in rr])) if rr else None
 out['actor_origin_position_discrepancy_rmse_m']=float(np.sqrt(np.mean([float(r['x_error_to_actor_m'])**2+float(r['y_error_to_actor_m'])**2 for r in ee]))) if ee else None
 out['actor_origin_velocity_discrepancy_rmse_mps']=float(np.sqrt(np.mean([float(r['vx_error_to_actor_fd_mps'])**2+float(r['vy_error_to_actor_fd_mps'])**2 for r in ee]))) if ee else None
 for m in MODELS[:-1]:
  values=[float(rows[i]['mode_'+m]) for i in indices if np.isfinite(float(rows[i]['mode_'+m]))]
  out['mean_mode_'+m]=float(np.mean(values)) if values else None
 return out


def run_variant(variant,R,models,kind,frontend,frames,obs,seed,output):
 cfg=CovarianceConfig(**frontend).validate().set_covariance(R)
 for model in models:
  print('Running',variant,model,kind,flush=True)
  rr=run_model(frames,obs,seed,model,kind,cfg);folder=output/variant/(model+'_'+kind);folder.mkdir(parents=True);write_csv(folder/'tracks.csv',rr)
 return variant


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('result',type=Path);ap.add_argument('candidate',type=Path);ap.add_argument('--evaluate-dataset',type=Path,required=True);ap.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));ap.add_argument('--filter',choices=('ekf','ukf'),default='ekf');ap.add_argument('--jobs',type=int,default=1,help='Parallel independent covariance variants, 1 to 6');ap.add_argument('--output',type=Path,default=Path('results/r_ablation'));args=ap.parse_args()
 if not 1<=args.jobs<=6:ap.error('--jobs must be between 1 and 6')
 c=json.loads((args.result/'config.json').read_text());check_source(c);candidate_doc=json.loads(args.candidate.read_text());candidate=load_candidate(args.candidate);baseline=Config(**c['frontend']).R();matrices=variants(baseline,candidate)
 frames,obs,seed=inference_inputs(args.result,c);sha=hashlib.sha256((args.result/'shared_frontend_tracks.csv').read_bytes()).hexdigest();same_recording=candidate_doc.get('provenance',{}).get('selected_observation_sha256')==sha
 output=args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');output.mkdir(parents=True,exist_ok=False)
 manifest={'protocol':'6 fixed R variants; sensor-only inference before truth evaluation','source_result':str(args.result),'source_config_sha256':hashlib.sha256((args.result/'config.json').read_bytes()).hexdigest(),'frozen_frontend_sha256':sha,'candidate_sha256':hashlib.sha256(args.candidate.read_bytes()).hexdigest(),'models':args.models,'filter':args.filter,'R_variants':{k:v.tolist() for k,v in matrices.items()},'Q':NOISE,'seed_index':seed[0],'Q_changed':False,'association_changed':False,'seed_changed':False,'bias_correction_applied':False,'same_recording_as_calibration':same_recording,'independent_validation':not same_recording,'caution':'Effective actor-origin-reference covariance, not clean instrument calibration. Actor/surface reference offsets remain. Separate file identity alone does not establish statistical independence.'}
 # Do not assert independence merely because file hashes differ.
 manifest['independent_validation']=False
 (output/'protocol.json').write_text(json.dumps(manifest,indent=2))
 if args.jobs==1:
  for variant,R in matrices.items():run_variant(variant,R,args.models,args.filter,c['frontend'],frames,obs,seed,output)
 else:
  from concurrent.futures import ProcessPoolExecutor,as_completed
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
   futures=[pool.submit(run_variant,variant,R,args.models,args.filter,c['frontend'],frames,obs,seed,output) for variant,R in matrices.items()]
   for future in as_completed(futures):print('Completed inference variant:',future.result(),flush=True)
 print('Inference completed for every variant. Opening truth for evaluation.',flush=True)
 # All inference is complete before reading trajectory truth or regime labels.
 truth=read(args.evaluate_dataset/'ground_truth.csv');by={int(r['frame']):r for r in truth}
 if len(by)!=len(truth) or set(by)!=set(f.frame for f in frames):raise ValueError('Evaluation truth frame mismatch')
 ordered=[by[f.frame] for f in frames]
 if not np.allclose([float(r['timestamp_s']) for r in ordered],[f.timestamp for f in frames],atol=1e-5,rtol=0):raise ValueError('Evaluation timestamp mismatch')
 t=np.array([float(r['elapsed_s']) for r in ordered]);phases=json.loads((args.evaluate_dataset/'regime_report.json').read_text())['phases'];subsets={'all_recorded':np.arange(len(t))}
 train=[];held=[];settings=candidate_doc['splitting']
 for p in phases:
  a,b=p['evaluation_window_s'];subsets['phase_'+p['phase']]=np.flatnonzero((t>=a)&(t<b))
  if same_recording:
   cut=a+settings['train_fraction']*(b-a);gap=settings['gap_s']/2
   train.extend(np.flatnonzero((t>=a)&(t<cut-gap)).tolist());held.extend(np.flatnonzero((t>=cut+gap)&(t<b)).tolist())
 if same_recording:subsets['calibration_blocks']=np.array(train,dtype=int);subsets['heldout_same_run_blocks']=np.array(held,dtype=int)
 summary=[];reference_metrics={};baseline_regression={}
 for variant in matrices:
  for model in args.models:
   folder=output/variant/(model+'_'+args.filter);raw=read(folder/'tracks.csv');rr=[]
   for r in raw:rr.append({k:v if k=='status' else int(v) if k=='frame' else float(v) for k,v in r.items()})
   evaluation,metrics=evaluate(args.evaluate_dataset,rr,folder)
   if not metrics['stationary_radar_check_passed']:raise ValueError('Evaluation radar moved')
   reference_metrics[variant+'_'+model]=metrics
   for subset,ix in subsets.items():summary.append(dict(variant=variant,model=model,subset=subset,**metric(rr,evaluation,ix)))
   if variant=='baseline' and (args.result/(model+'_'+args.filter)/'tracks.csv').exists():
    old=read(args.result/(model+'_'+args.filter)/'tracks.csv');diff={}
    for key in ('x_m','y_left_m','vx_mps','vy_left_mps','prefit_nis'):
     a=np.array([float(r[key]) for r in old]);b=np.array([r[key] for r in rr]);np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9,equal_nan=True);diff[key]=float(np.nanmax(abs(a-b)))
    baseline_regression[model]=diff
 write_csv(output/'comparison.csv',summary);(output/'evaluation_reference.json').write_text(json.dumps(reference_metrics,indent=2));(output/'baseline_regression.json').write_text(json.dumps(baseline_regression,indent=2))
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(14,5));x=np.arange(len(args.models));width=.8/len(matrices)
 for j,v in enumerate(matrices):
  for ax,key,title in zip(axes,('actor_origin_velocity_discrepancy_rmse_mps','actor_origin_position_discrepancy_rmse_m'),('Velocity discrepancy [m/s]','Position discrepancy [m]')):
   selected=[next(r for r in summary if r['variant']==v and r['model']==m and r['subset']=='all_recorded') for m in args.models]
   ax.bar(x-.4+width/2+j*width,[r[key] for r in selected],width,label=v);ax.set(xticks=x,xticklabels=args.models,ylabel=title);ax.grid(axis='y',alpha=.2)
 axes[0].legend(fontsize=8);fig.suptitle('Same-run R sensitivity: actor-origin discrepancy, surface-reference mismatch retained');fig.tight_layout();fig.savefig(output/'comparison.png',dpi=140);plt.close(fig)
 if 'IMM' in args.models:
  fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True,sharey=True)
  for ax,v in zip(axes.flat,matrices):
   rr=read(output/v/('IMM_'+args.filter)/'tracks.csv')
   for m in MODELS[:-1]:ax.plot(t,[float(r['mode_'+m]) for r in rr],label=m)
   for p in phases:
    a,b=p['evaluation_window_s'];ax.axvspan(a,b,color='gray',alpha=.06)
   ax.set(title=v,ylim=(0,1),xlabel='Elapsed time [s]',ylabel='IMM probability');ax.grid(alpha=.2)
  axes.flat[0].legend();fig.suptitle('Frozen observations and Q; changing only measurement covariance');fig.tight_layout();fig.savefig(output/'imm_probabilities.png',dpi=140);plt.close(fig)
 print(json.dumps([r for r in summary if r['subset']=='all_recorded'],indent=2));print('Saved:',output,flush=True)
if __name__=='__main__':main()
