"""Optional sensor-only sensitivity replay with a full effective 3x3 R.
Consumes the ORIGINAL frozen selections and seed; never re-associates using truth.
"""
import argparse,json,hashlib,shutil
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import Perception
from ..pipeline import Config
from ..motion_compare import run_model,MODELS,NOISE
from ..run import write_csv,evaluate
from .assess import read

class CovarianceConfig(Config):
 def set_covariance(self,R):
  R=np.array(R,float,copy=True)
  if R.shape!=(3,3) or not np.isfinite(R).all() or not np.allclose(R,R.T,atol=1e-12,rtol=0):raise ValueError('R must be finite symmetric 3x3')
  np.linalg.cholesky(R);self._override=R;return self
 def R(self):return self._override.copy() if hasattr(self,'_override') else super().R()

def load_candidate(path):
 d=json.loads(Path(path).read_text())
 if d.get('schema')!='carla_effective_R_v1' or d.get('measurement_order')!=['range_m','bearing_rad','rate_mps']:raise ValueError('Wrong candidate schema/measurement order')
 if d.get('bias_applied_to_tracker') is not False:raise ValueError('This runner supports covariance only; no reference/bias correction')
 return CovarianceConfig().set_covariance(d['R']).R()

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('result',type=Path);ap.add_argument('--experimental-R',type=Path,help='Explicit opt-in to effective actor-origin-reference covariance, not calibrated instrument noise');ap.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));ap.add_argument('--filter',choices=('ekf','ukf'),default='ekf');ap.add_argument('--output',type=Path,default=Path('results/r_sensitivity'));ap.add_argument('--evaluate-dataset',type=Path);args=ap.parse_args()
 c=json.loads((args.result/'config.json').read_text());root=Path(Perception.__file__).resolve().parent.parent
 for original,digest in c['source_sha256'].items():
  rel=original[original.index('Perception/'):]
  if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Source differs from recorded baseline: '+rel)
 if c['process_noise']!=NOISE:raise ValueError('Current Q settings differ from original baseline')
 cfg=CovarianceConfig(**c['frontend']).validate();candidate=None
 if args.experimental_R:
  cfg.set_covariance(load_candidate(args.experimental_R));candidate=str(args.experimental_R)
  print('EXPERIMENTAL effective-reference R; mean bias NOT applied; frozen baseline associations retained.',flush=True)
 front=read(args.result/'shared_frontend_tracks.csv');frames=[SimpleNamespace(frame=int(r['frame']),timestamp=float(r['timestamp_s'])) for r in front]
 if len({f.frame for f in frames})!=len(frames) or not np.allclose(np.diff([f.timestamp for f in frames]),.05,atol=1e-5,rtol=0):raise ValueError('Need unique 20-Hz frames')
 # Keep the original sensor-only seed, independent of candidate covariance.
 seed_paths=sorted(args.result.glob('*/tracks.csv'))
 if not seed_paths:raise ValueError('No saved tracks for common seed index')
 old=read(seed_paths[0]);start=next(i for i,r in enumerate(old) if r['status']=='initialized')
 if [int(r['frame']) for r in old]!=[f.frame for f in frames]:raise ValueError('Seed/result frame mismatch')
 seed=(start,np.array(c['initial_common_mean']),np.array(c['initial_common_covariance']))
 observations={int(r['frame']):np.array([float(r[k]) for k in ('selected_range_m','selected_bearing_rad','selected_rate_mps')]) for r in front if int(r['selected_candidate'])>=0}
 o=args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');o.mkdir(parents=True,exist_ok=False)
 for name in ('shared_frontend_tracks.csv','candidates.csv'):
  if (args.result/name).exists():shutil.copyfile(args.result/name,o/name)
 cfgout=dict(c);cfgout.update(measurement_R_override=cfg.R().tolist(),R_candidate_path=candidate,R_candidate_sha256=hashlib.sha256(args.experimental_R.read_bytes()).hexdigest() if args.experimental_R else None,bias_correction_applied=False,policy='Original frozen associations and common seed, Q unchanged; same-run sensitivity replay, not independent calibration validation')
 (o/'config.json').write_text(json.dumps(cfgout,indent=2))
 results={};summary={'R':cfg.R().tolist(),'bias_correction_applied':False,'Q_changed':False,'association_changed':False,'independent_validation':False}
 for name in args.models:
  print('Running',name,args.filter,flush=True);rr=run_model(frames,observations,seed,name,args.filter,cfg);folder=o/(name+'_'+args.filter);folder.mkdir();write_csv(folder/'tracks.csv',rr);results[name]=rr
  valid=[r for r in rr if np.isfinite(r['prefit_nis'])]
  summary[name]=dict(observation_frames=len(valid),mean_nis=float(np.mean([r['prefit_nis'] for r in valid])),prefit_rate_rmse_mps=float(np.sqrt(np.mean([r['prefit_rate_residual_mps']**2 for r in valid]))))
 # Truth is opened only after every requested filter has completed.
 if args.evaluate_dataset:
  for name,rr in results.items():_,metrics=evaluate(args.evaluate_dataset,rr,o/(name+'_'+args.filter));summary[name]['evaluation']=metrics
 (o/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('Saved:',o)
if __name__=='__main__':main()
