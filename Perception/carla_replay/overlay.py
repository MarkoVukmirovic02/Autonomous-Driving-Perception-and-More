"""Evaluation-only radar/cluster/track overlay. Never updates a tracker.
python -m Perception.carla_replay.overlay DATASET RESULT --report
Use --snapshot output.png --index 200 without a GUI, or set MPLBACKEND=QtAgg.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from .pipeline import Config,load_frames,read_csv,preprocess


def rotation(row,prefix):
    """CARLA native transform rotation (degrees); not a right-handed Euler helper."""
    roll,pitch,yaw=np.deg2rad([float(row[f'{prefix}_{a}_deg']) for a in ('roll','pitch','yaw')])
    sr,cr=np.sin(roll),np.cos(roll);sp,cp=np.sin(pitch),np.cos(pitch);sy,cy=np.sin(yaw),np.cos(yaw)
    return np.array([[cp*cy,cy*sp*sr-sy*cr,-cy*sp*cr-sy*sr],
                     [cp*sy,sy*sp*sr+cy*cr,-sy*sp*cr+cy*sr],
                     [sp,-cp*sr,cp*cr]])


def position(row,prefix):
    return np.array([float(row[f'{prefix}_{a}_m']) for a in ('x','y','z')])


def raw_xyz(points):
    if len(points)==0: return np.empty((0,3))
    r,a,e,_=points.T
    return np.column_stack([r*np.cos(e)*np.cos(a),-r*np.cos(e)*np.sin(a),r*np.sin(e)])


def target_coordinates(canonical_xyz,truth):
    native=canonical_xyz*np.array([1,-1,1])
    world=native@rotation(truth,'radar').T+position(truth,'radar')
    return (world-position(truth,'target'))@rotation(truth,'target')


def corners(truth,metadata):
    offset=np.array(metadata['target_bbox_offset']);extent=np.array(metadata['target_bbox_extent'])
    local=offset+np.array(list(itertools.product((-1,1),repeat=3)))*extent
    world=local@rotation(truth,'target').T+position(truth,'target')
    native=(world-position(truth,'radar'))@rotation(truth,'radar')
    return native*np.array([1,-1,1])


def hull(points):
    p=sorted(set(map(tuple,points)))
    if len(p)<=2: return np.array(p)
    def cross(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower=[];upper=[]
    for v in p:
        while len(lower)>=2 and cross(lower[-2],lower[-1],v)<=0: lower.pop()
        lower.append(v)
    for v in reversed(p):
        while len(upper)>=2 and cross(upper[-2],upper[-1],v)<=0: upper.pop()
        upper.append(v)
    return np.array(lower[:-1]+upper[:-1])


def component_members(points,cfg):
    if len(points)==0: return []
    d=points[:,None,:]-points[None,:,:]
    adjacent=((d[:,:,:2]**2).sum(2)<=cfg.cluster_distance**2)&(np.abs(d[:,:,2])<=cfg.cluster_rate_distance)
    seen=np.zeros(len(points),bool);groups=[]
    for seed in range(len(points)):
        if seen[seed]: continue
        seen[seed]=True;stack=[seed];members=[]
        while stack:
            i=stack.pop();members.append(i)
            new=np.flatnonzero(adjacent[i]&~seen);seen[new]=True;stack.extend(new.tolist())
        if len(members)>=cfg.min_points: groups.append(np.array(members))
    return groups


class Recording:
    def __init__(self,dataset,result):
        self.folder,self.metadata,self.frames=load_frames(dataset)
        self.result=Path(result)
        config=json.loads((self.result/'config.json').read_text())
        self.cfg=Config(**config['config']).validate()
        self.kind=config['filter']
        self.tracks={int(r['frame']):r for r in read_csv(self.result/'tracks.csv')}
        self.truth={int(r['frame']):r for r in read_csv(self.folder/'ground_truth.csv')}
        self.candidates={f.frame:[] for f in self.frames}
        for row in read_csv(self.result/'candidates.csv'):
            self.candidates[int(row['frame'])].append(row)
        self.phases={int(r['frame']):r['phase'] for r in read_csv(self.folder/'scenario.csv')}
        self.times=np.array([f.timestamp for f in self.frames]);self.times-=self.times[0]
        for f in self.frames:
            for mapping in (self.tracks,self.truth):
                if f.frame not in mapping or abs(float(mapping[f.frame]['timestamp_s'])-f.timestamp)>1e-5:
                    raise ValueError('Dataset/result frame or timestamp mismatch')
            truth=self.truth[f.frame]
            origin=(position(truth,'target')-position(truth,'radar'))@rotation(truth,'radar')
            expected=np.array([float(truth['target_r'+a+'_m']) for a in ('x','y','z')])
            if np.max(np.abs(origin-expected))>1e-4: raise ValueError('Transform convention validation failed')

    def frame(self,i):
        f=self.frames[i];track=self.tracks[f.frame];truth=self.truth[f.frame]
        raw=raw_xyz(f.points);cfg=self.cfg
        r,a,e,v=f.points.T
        mask=(np.abs(e)<=np.deg2rad(cfg.max_elevation_deg))&(raw[:,2]>=cfg.min_height)&(raw[:,2]<=cfg.max_height)&(r>.1)
        xyz=raw[mask];processed=preprocess(f.points,cfg)
        groups=component_members(processed,cfg)
        rows=self.candidates[f.frame]
        if len(groups)!=len(rows): raise ValueError('Saved candidates differ from reconstructed clustering')
        by_index={int(c['candidate']):c for c in rows}
        for j,members in enumerate(groups):
            c=by_index[j]
            if not np.allclose(processed[members,:2].mean(0),[float(c['x_m']),float(c['y_left_m'])],atol=1e-7,rtol=0):
                raise ValueError('Candidate reconstruction does not match saved result')
        chosen=int(track['selected_candidate'])
        selected=xyz[groups[chosen]] if chosen>=0 else np.empty((0,3))
        return f,track,truth,raw,selected,rows

    def report(self):
        offset=np.array(self.metadata['target_bbox_offset']);extent=np.array(self.metadata['target_bbox_extent'])
        stats={};total=inside_total=centroid_inside=selected_frames=0
        deviations=[];rear_deviations=[];track_deviations=[]
        details=[]
        for i in range(len(self.frames)):
            f,track,truth,raw,selected,rows=self.frame(i)
            if len(selected)==0: continue
            local=target_coordinates(selected,truth)
            inside=np.all(np.abs(local-offset)<=extent+0.05,axis=1)
            mean=selected.mean(0)
            cin=bool(np.all(np.abs(target_coordinates(mean[None,:],truth)[0]-offset)<=extent+0.05))
            center_x=float(truth['target_rx_m'])
            bbox=corners(truth,self.metadata)
            dx=float(mean[0]-center_x)
            drear=float(mean[0]-bbox[:,0].min())
            phase=self.phases[f.frame]
            stats.setdefault(phase,[]).append([dx,drear])
            total+=len(selected);inside_total+=int(inside.sum());selected_frames+=1;centroid_inside+=cin
            deviations.append(dx);rear_deviations.append(drear)
            track_deviations.append(float(track['x_m'])-center_x)
            details.append({'frame':f.frame,'phase':phase,'selected_returns':len(selected),
                'returns_inside_expanded_bbox':int(inside.sum()),'centroid_inside_expanded_bbox':cin,
                'centroid_x_minus_actor_x_m':dx,'centroid_x_minus_bbox_min_x_m':drear})
        report={'filter':self.kind,'bbox_tolerance_m':.05,'selected_frames':selected_frames,
                'selected_return_count':total,'inside_expanded_bbox_count':inside_total,
                'inside_expanded_bbox_fraction':inside_total/total if total else None,
                'centroid_inside_expanded_bbox_frames':centroid_inside,
                'mean_centroid_x_minus_actor_x_m':float(np.mean(deviations)) if deviations else None,
                'mean_track_x_minus_actor_x_m':float(np.mean(track_deviations)) if deviations else None,
                'mean_centroid_x_minus_bbox_min_x_m':float(np.mean(rear_deviations)) if deviations else None,
                'phase_means':{k:{'centroid_minus_actor_m':float(np.mean(v,axis=0)[0]),
                                  'centroid_minus_bbox_min_x_m':float(np.mean(v,axis=0)[1])} for k,v in stats.items()},
                'interpretation':'Evaluation-only geometric consistency check; bounding-box inclusion is not simulator object-ID attribution. No tracking rerun or truth-based correction.'}
        return report,details


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset');parser.add_argument('result')
    parser.add_argument('--index',type=int,default=200)
    parser.add_argument('--report',action='store_true',help='Write evaluation geometry report and exit unless snapshot requested')
    parser.add_argument('--snapshot',type=Path)
    args=parser.parse_args()
    rec=Recording(args.dataset,args.result)
    if not 0<=args.index<len(rec.frames): parser.error('index out of range')
    if args.report:
        report,details=rec.report()
        dest=rec.result/'geometry_report.json';dest.write_text(json.dumps(report,indent=2)+'\n')
        if details:
            with (rec.result/'geometry_frames.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
        print(json.dumps(report,indent=2));print('Saved:',dest)
        if args.snapshot is None: return
    import matplotlib
    if args.snapshot: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon
    from matplotlib.widgets import Slider,Button
    fig,(ax,rv)=plt.subplots(1,2,figsize=(13,7))
    fig.subplots_adjust(bottom=.23,top=.87,wspace=.35)
    norm=Normalize(-2.5,2.5)
    dots=ax.scatter([],[],c=[],cmap='coolwarm',norm=norm,s=20,alpha=.6,label='Raw radar returns')
    highlight=ax.scatter([],[],facecolors='none',edgecolors='limegreen',s=90,linewidths=1.5,label='Selected component returns')
    candidates=ax.scatter([],[],c='gray',marker='+',s=55,label='Candidate centroids')
    estimate,=ax.plot([],[],'D',color='royalblue',ms=7,label='Estimated cluster-reference state')
    actor,=ax.plot([],[],'x',color='darkorange',ms=9,mew=2,label='Actor origin — evaluation only')
    box=Polygon(np.zeros((4,2)),closed=True,fill=False,edgecolor='darkorange',linewidth=1.8,label='Target 3D bbox projection — truth')
    ax.add_patch(box)
    ax.set(xlim=(-5,5),ylim=(5,48),xlabel='Native right y [m]',ylabel='Forward x [m]',title='Target-region view (axes not to equal scale)')
    ax.legend(loc='upper right',fontsize=7)
    doppler=rv.scatter([],[],c=[],cmap='coolwarm',norm=norm,s=20,alpha=.65)
    selected_z,=rv.plot([],[],'o',mfc='none',mec='limegreen',ms=11,mew=2,label='Selected candidate')
    predicted_z,=rv.plot([],[],'D',color='royalblue',ms=6,label='State projection')
    rv.set(xlim=(0,85),ylim=(-3,3),xlabel='Range [m]',ylabel='Radial velocity [m/s]',title='Raw slant returns / planar candidate and state')
    rv.axhline(0,color='gray',lw=.8);rv.legend(fontsize=8)
    for a in (ax,rv): a.grid(alpha=.25)
    title=fig.suptitle('')
    note=fig.text(.1,.13,'',fontsize=9)
    slider=Slider(fig.add_axes([.18,.06,.6,.03]),'Frame index',0,len(rec.frames)-1,valinit=args.index,valstep=1)
    button=Button(fig.add_axes([.83,.045,.1,.055]),'Play')
    playing=False
    def draw(index):
        i=int(index);f,t,g,p,s,cs=rec.frame(i)
        dots.set_offsets(np.column_stack([-p[:,1],p[:,0]]));dots.set_array(f.points[:,3])
        highlight.set_offsets(np.column_stack([-s[:,1],s[:,0]]))
        candidates.set_offsets(np.array([[-float(c['y_left_m']),float(c['x_m'])] for c in cs]).reshape(-1,2))
        x,y,vx,vy=(float(t[k]) for k in ('x_m','y_left_m','vx_mps','vy_left_mps'))
        estimate.set_data([-y],[x]);actor.set_data([float(g['target_ry_m'])],[float(g['target_rx_m'])])
        outline=hull(corners(g,rec.metadata)[:,[1,0]]*np.array([-1,1]));box.set_xy(outline)
        doppler.set_offsets(f.points[:,[0,3]]);doppler.set_array(f.points[:,3])
        if int(t['selected_candidate'])>=0:
            selected_z.set_data([float(t['selected_range_m'])],[float(t['selected_rate_mps'])])
        else: selected_z.set_data([],[])
        r=np.hypot(x,y)
        if np.isfinite(r) and r>0: predicted_z.set_data([r],[(x*vx+y*vy)/r])
        else: predicted_z.set_data([],[])
        title.set_text(f'{rec.kind.upper()} | frame {f.frame} | t={rec.times[i]:.2f}s | {rec.phases[f.frame]} | {t["status"]}')
        note.set_text(f'{len(p)} raw returns | {len(s)} selected returns | '
                      'Green = saved selection; orange = evaluation truth. No truth-based tracking correction.')
        fig.canvas.draw_idle()
    def pause():
        nonlocal playing
        playing=False;button.label.set_text('Play')
    def toggle(_=None):
        nonlocal playing
        if playing: pause()
        else:
            if int(slider.val)==len(rec.frames)-1: slider.set_val(0)
            playing=True;button.label.set_text('Pause')
        fig.canvas.draw_idle()
    def step():
        if not playing: return
        i=int(slider.val)
        if i>=len(rec.frames)-1: pause();return
        slider.set_val(i+1)
    def key(e):
        if e.key in (' ','space'): toggle()
        elif e.key in ('left','right'):
            pause();slider.set_val(np.clip(int(slider.val)+(1 if e.key=='right' else -1),0,len(rec.frames)-1))
    slider.on_changed(draw);button.on_clicked(toggle);fig.canvas.mpl_connect('key_press_event',key)
    timer=fig.canvas.new_timer(interval=max(1,int(1000*np.median(np.diff(rec.times)))))
    timer.add_callback(step);draw(args.index)
    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.snapshot,dpi=150);plt.close(fig)
        print('Saved:',args.snapshot)
    else:
        print('Space/play: playback. Arrows: step. Slider: seek. Approximate playback timing.')
        timer.start();plt.show();timer.stop()

if __name__=='__main__': main()
