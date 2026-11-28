"""Assess selected cluster observations against actor-origin truth OFFLINE.
This is an effective-reference error model, not instrument-noise calibration.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from ..pipeline import Config
from ..view_comparison import rotation,position

KEYS=('range_m','bearing_rad','rate_mps')

def read(path):
 with Path(path).open() as f:return list(csv.DictReader(f))
def write(path,rows):
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wrap(x):return (np.asarray(x)+np.pi)%(2*np.pi)-np.pi

def align(reference,observations):
 def index(rows):
  by={int(r['frame']):r for r in rows}
  if len(by)!=len(rows):raise ValueError('Duplicate frame IDs')
  return by
 truth=index(reference);obs=index(observations)
 if set(truth)!=set(obs):raise ValueError('Reference and observation frame sets differ')
 pairs=[(truth[k],obs[k]) for k in sorted(truth)]
 if any(abs(float(a['timestamp_s'])-float(b['timestamp_s']))>1e-5 for a,b in pairs):raise ValueError('Frame timestamps differ')
 times=np.array([float(a['timestamp_s']) for a,b in pairs])
 if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Invalid timestamp order')
 return pairs

def centered(errors,mean=None):
 e=np.asarray(errors,float)
 if e.ndim!=2 or e.shape[1]!=3 or len(e)<2 or not np.isfinite(e).all():raise ValueError('Need at least two finite 3D errors')
 if mean is None:
  mean=e.mean(axis=0);mean[1]=np.arctan2(np.sin(e[:,1]).mean(),np.cos(e[:,1]).mean())
 d=e-mean;d[:,1]=wrap(d[:,1]);return np.asarray(mean),d

def fit(errors,shrinkage=.05):
 if not 0<=shrinkage<=1:raise ValueError('Invalid shrinkage')
 mean,d=centered(errors);raw=d.T@d/(len(d)-1);std=np.sqrt(np.diag(raw))
 if np.any(std<=1e-12):raise ValueError('Degenerate calibration variance; inspect data instead of inventing noise')
 corr=raw/np.outer(std,std);reg=(1-shrinkage)*corr+shrinkage*np.eye(3)
 vals,vec=np.linalg.eigh(reg);reg=(vec*np.maximum(vals,1e-8))@vec.T
 R=reg*np.outer(std,std);return mean,raw,R

def diagnostics(errors,mean,R):
 _,d=centered(errors,mean);en=np.einsum('ni,ij,nj->n',d,np.linalg.inv(R),d)
 sign,ld=np.linalg.slogdet(R)
 if sign<=0:raise ValueError('Covariance not positive definite')
 return dict(samples=len(d),mean_error=centered(errors)[0].tolist(),mean_residual_after_training_bias=(np.mean(d,axis=0)).tolist(),rms_about_supplied_mean=np.sqrt(np.mean(d*d,axis=0)).tolist(),mean_mahalanobis_energy=float(en.mean()),fraction_energy_le_7_815=float(np.mean(en<=7.815)),mean_gaussian_log_score=float(np.mean(-.5*(en+ld+3*np.log(2*np.pi)))))

def reference_measurement(row):
 # Sensor-aligned native FRU -> canonical FLU; relative Cartesian velocities.
 native=(position(row,'target')-position(row,'radar'))@rotation(row,'radar')
 logged=np.array([float(row['target_r'+a+'_m']) for a in ('x','y','z')])
 if not np.allclose(native,logged,atol=1e-4,rtol=0):raise ValueError('Transform convention mismatch')
 xy=native[:2]*[1,-1];r=np.linalg.norm(xy)
 if r<=.1:raise ValueError('Reference too close to radar')
 vworld=np.array([float(row['target_v'+a+'_mps'])-float(row['radar_v'+a+'_fd_mps']) for a in ('x','y','z')])
 vel=(vworld@rotation(row,'radar'))[:2]*[1,-1]
 h=np.array([r,np.arctan2(xy[1],xy[0]),xy@vel/r])
 forward_native=rotation(row,'radar').T@rotation(row,'target')[:,0]
 body_bearing=np.arctan2(-forward_native[1],forward_native[0]);aspect=abs(float(wrap(body_bearing-h[1])))
 return h,float(np.rad2deg(aspect))

def acf(rows,mean):
 e=np.array([[r['error_'+k] for k in KEYS] for r in rows]);_,d=centered(e,mean);out={}
 # Only consecutive source frames; never correlate across association gaps.
 dt=np.diff([r['timestamp_s'] for r in rows]);spacing=float(np.median(dt));pairs=np.isclose(dt,spacing,rtol=0,atol=1e-5)&(np.diff([r['frame'] for r in rows])==1)
 for j,k in enumerate(KEYS):
  a=d[:-1,j][pairs];b=d[1:,j][pairs]
  out[k]=float(np.corrcoef(a,b)[0,1]) if len(a)>2 and np.std(a)>1e-12 and np.std(b)>1e-12 else None
 return dict(consecutive_pairs=int(pairs.sum()),lag1_correlation=out)

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('dataset',type=Path);ap.add_argument('result',type=Path);ap.add_argument('--output',type=Path,default=Path('results/r_calibration'));ap.add_argument('--train-fraction',type=float,default=.6);ap.add_argument('--gap-s',type=float,default=1.);ap.add_argument('--shrinkage',type=float,default=.05);args=ap.parse_args()
 if not .2<=args.train_fraction<=.8 or args.gap_s<0:ap.error('Invalid split settings')
 cfg=json.loads((args.result/'config.json').read_text());baseline=Config(**cfg['frontend']).R();truth=read(args.dataset/'ground_truth.csv');front=read(args.result/'shared_frontend_tracks.csv');pairs=align(truth,front)
 # Fixed-radar baseline contract.
 rp=np.array([position(r,'radar') for r,_ in pairs]);ra=np.array([[float(r['radar_'+k+'_deg']) for k in ('roll','pitch','yaw')] for r,_ in pairs]);angles=wrap(np.deg2rad(ra-ra[0]))
 if np.max(np.linalg.norm(rp-rp[0],axis=1))>.1 or np.max(abs(angles))>np.deg2rad(.2):raise ValueError('This assessment requires a stationary radar')
 phases=json.loads((args.dataset/'regime_report.json').read_text())['phases'];rows=[]
 for ref,obs in pairs:
  if int(obs['selected_candidate'])<0:continue
  h,aspect=reference_measurement(ref);z=np.array([float(obs['selected_'+k]) for k in ('range_m','bearing_rad','rate_mps')]);e=z-h;e[1]=wrap(e[1]);elapsed=float(ref['elapsed_s']);phase='outside_trimmed_plateaus';split='excluded'
  for p in phases:
   a,b=p['evaluation_window_s']
   if a<=elapsed<b:
    phase=p['phase'];cut=a+args.train_fraction*(b-a)
    split='train' if elapsed<cut-args.gap_s/2 else 'heldout' if elapsed>=cut+args.gap_s/2 else 'gap';break
  if not np.isfinite(e).all():raise ValueError('Nonfinite observation/reference')
  row=dict(frame=int(ref['frame']),timestamp_s=float(ref['timestamp_s']),elapsed_s=elapsed,phase=phase,split=split,frontend_status=obs['status'],reference_range_m=h[0],aspect_deg=aspect)
  row.update({'error_'+k:float(v) for k,v in zip(KEYS,e)});rows.append(row)
 train=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']=='heldout']
 if min(len(train),len(held))<30:raise ValueError('Insufficient calibration/heldout observations')
 errors=lambda rr:np.array([[r['error_'+k] for k in KEYS] for r in rr]);mean,raw,R=fit(errors(train),args.shrinkage);stats=[]
 groups=[('phase',p['phase'],[r for r in rows if r['phase']==p['phase']]) for p in phases]
 for a,b in [(0,30),(30,60),(60,100),(100,1e9)]:groups.append(('range',f'{a:g}-{b:g}m',[r for r in rows if a<=r['reference_range_m']<b and r['split'] in ('train','heldout')]))
 for a,b in [(0,45),(45,90),(90,135),(135,181)]:groups.append(('aspect',f'{a}-{b}deg',[r for r in rows if a<=r['aspect_deg']<b and r['split'] in ('train','heldout')]))
 for typ,label,rr in groups:
  for split in ('train','heldout'):
   rr=[r for r in rr if r['split']==split]
   if len(rr)<2:continue
   mu,d=centered(errors(rr));std=np.std(d,axis=0,ddof=1);record=dict(group=typ,label=label,split=split,samples=len(rr))
   record.update({'mean_'+k:float(v) for k,v in zip(KEYS,mu)});record.update({'std_'+k:float(v) for k,v in zip(KEYS,std)});stats.append(record)
 o=args.output;o.mkdir(parents=True,exist_ok=True);write(o/'reference_errors.csv',rows);write(o/'geometry_statistics.csv',stats)
 out=dict(schema='carla_effective_R_v1',status='diagnostic_only_not_clean_sensor_calibration',reference='actor origin; operational observation is visible-surface cluster',measurement_order=list(KEYS),doppler_reference='reported actor velocity projected onto planar actor-origin LOS; not position-derived velocity',R=R.tolist(),raw_centered_covariance=raw.tolist(),training_mean_error=mean.tolist(),bias_applied_to_tracker=False,shrinkage=args.shrinkage,baseline_R=baseline.tolist(),splitting=dict(train_fraction=args.train_fraction,gap_s=args.gap_s,policy='early/late temporal blocks within each trimmed plateau; same recording, correlated, not independent validation'),train=diagnostics(errors(train),mean,R),heldout_with_training_bias=diagnostics(errors(held),mean,R),heldout_without_bias_correction=diagnostics(errors(held),np.zeros(3),R),baseline_heldout_without_bias_correction=diagnostics(errors(held),np.zeros(3),baseline),train_temporal=acf(train,mean),heldout_temporal=acf(held,mean),limitations=['Actor-origin/surface geometry and association errors remain in residuals','Only already-selected observations: conditional selection bias; identity not guaranteed','Global centering removes only one average offset, not geometry-dependent bias','Position/velocity sampling discrepancy remains; reported velocity Doppler reference is explicit','No independent-trial chi-square confidence or coverage claim','Candidate is not a direct runtime noise estimate; a matched observation reference is unresolved'],provenance=dict(dataset=str(args.dataset),result=str(args.result),selected_observation_sha256=hashlib.sha256((args.result/'shared_frontend_tracks.csv').read_bytes()).hexdigest()))
 (o/'candidate_R.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(3,2,figsize=(13,10));labels=['Range error to actor origin [m]','Bearing error [deg]','Doppler error [m/s]']
 for j,k in enumerate(KEYS):
  factor=180/np.pi if j==1 else 1
  for split,color in [('train','tab:blue'),('heldout','tab:orange')]:
   rr=[r for r in rows if r['split']==split];y=np.array([r['error_'+k] for r in rr])*factor
   axes[j,0].scatter([r['elapsed_s'] for r in rr],y,s=4,c=color,label=split);axes[j,1].scatter([r['reference_range_m'] for r in rr],y,s=4,c=color,label=split)
  axes[j,0].set(ylabel=labels[j],xlabel='Elapsed time [s]');axes[j,1].set(xlabel='Actor-origin planar range [m]');axes[j,0].legend();axes[j,0].grid(alpha=.2);axes[j,1].grid(alpha=.2)
 fig.suptitle('Effective observation/reference errors — includes surface offsets; not instrument noise');fig.tight_layout();fig.savefig(o/'error_diagnostics.png',dpi=130);plt.close(fig)
 print(json.dumps({k:out[k] for k in ('status','training_mean_error','R','train','heldout_with_training_bias','heldout_without_bias_correction','train_temporal')},indent=2));print('Saved:',o)
if __name__=='__main__':main()
