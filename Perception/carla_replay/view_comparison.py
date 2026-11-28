"""Animate saved radar motion-model comparison; no tracking or truth correction.
python -m Perception.carla_replay.view_comparison DATASET RESULT --truth
--video output.mp4 --stride 4 exports 5 fps from a 20 Hz recording at real-time speed.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from .pipeline import Config,load_frames,preprocess,read_csv


def rotation(row,prefix):
    roll,pitch,yaw=np.deg2rad([float(row[f'{prefix}_{a}_deg']) for a in ('roll','pitch','yaw')])
    sr,cr=np.sin(roll),np.cos(roll);sp,cp=np.sin(pitch),np.cos(pitch);sy,cy=np.sin(yaw),np.cos(yaw)
    return np.array([[cp*cy,cy*sp*sr-sy*cr,-cy*sp*cr-sy*sr],
                     [cp*sy,sy*sp*sr+cy*cr,-sy*sp*cr+cy*sr],
                     [sp,-cp*sr,cp*cr]])


def position(row,prefix):
    return np.array([float(row[f'{prefix}_{a}_m']) for a in ('x','y','z')])


def bbox_xy(row,metadata):
    offset=np.array(metadata['target_bbox_offset']);extent=np.array(metadata['target_bbox_extent'])
    local=offset+np.array(list(itertools.product((-1,1),repeat=3)))*extent
    world=local@rotation(row,'target').T+position(row,'target')
    native=(world-position(row,'radar'))@rotation(row,'radar')
    # Convex hull of projected corners, in forward/left coordinates.
    points=sorted(set(map(tuple,native[:,:2]*[1,-1])))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lower=[];upper=[]
    for p in points:
        while len(lower)>=2 and cross(lower[-2],lower[-1],p)<=0:lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper)>=2 and cross(upper[-2],upper[-1],p)<=0:upper.pop()
        upper.append(p)
    return np.array(lower[:-1]+upper[:-1])


def members(points,cfg):
    if len(points)==0:return []
    d=points[:,None,:]-points[None,:,:]
    adjacent=((d[:,:,:2]**2).sum(2)<=cfg.cluster_distance**2)&(np.abs(d[:,:,2])<=cfg.cluster_rate_distance)
    seen=np.zeros(len(points),bool);groups=[]
    for seed in range(len(points)):
        if seen[seed]:continue
        seen[seed]=True;stack=[seed];group=[]
        while stack:
            i=stack.pop();group.append(i)
            new=np.flatnonzero(adjacent[i]&~seen);seen[new]=True;stack.extend(new.tolist())
        if len(group)>=cfg.min_points:groups.append(np.array(group))
    return groups


class ComparisonData:
    def __init__(self,dataset,result,truth=False):
        self.folder,self.metadata,self.frames=load_frames(dataset)
        self.result=Path(result)
        config=json.loads((self.result/'config.json').read_text())
        self.cfg=Config(**config['frontend'])
        ids=[f.frame for f in self.frames]
        self.times=np.array([f.timestamp for f in self.frames]);self.times-=self.times[0]
        def aligned(path):
            rows=read_csv(path);by={int(r['frame']):r for r in rows}
            if len(by)!=len(rows) or set(by)!=set(ids):raise ValueError('Missing or duplicate frame IDs in '+str(path))
            output=[by[k] for k in ids]
            if not np.allclose([float(r['timestamp_s']) for r in output],[f.timestamp for f in self.frames],rtol=0,atol=1e-5):
                raise ValueError('Timestamp mismatch in '+str(path))
            return output
        self.frontend=aligned(self.result/'shared_frontend_tracks.csv')
        self.candidates={f.frame:[] for f in self.frames}
        for row in read_csv(self.result/'candidates.csv'):
            if int(row['frame']) not in self.candidates:raise ValueError('Unlisted candidate frame')
            self.candidates[int(row['frame'])].append(row)
        self.models={}
        for path in sorted(self.result.glob('*/tracks.csv')):
            rows=aligned(path)
            self.models[path.parent.name]={'rows':rows,
                'state':np.array([[float(r[k]) for k in ('x_m','y_left_m','vx_mps','vy_left_mps')] for r in rows])}
        if not self.models:raise ValueError('No model tracks found in result folder')
        self.truth=aligned(self.folder/'ground_truth.csv') if truth else None
        self.truth_xy=None if self.truth is None else np.array([[float(r['target_rx_m']),-float(r['target_ry_m'])] for r in self.truth])
        if self.truth:
            for row in self.truth:
                native=(position(row,'target')-position(row,'radar'))@rotation(row,'radar')
                if not np.allclose(native,[float(row['target_r'+a+'_m']) for a in ('x','y','z')],atol=1e-4,rtol=0):
                    raise ValueError('Recorded transform convention check failed')
        self._cache={}

    def geometry(self,i):
        if i in self._cache:return self._cache[i]
        f=self.frames[i];p=f.points;r,a,e,v=p.T
        raw=np.column_stack([r*np.cos(e)*np.cos(a),-r*np.cos(e)*np.sin(a),r*np.sin(e)])
        cfg=self.cfg
        mask=(np.abs(e)<=np.deg2rad(cfg.max_elevation_deg))&(raw[:,2]>=cfg.min_height)&(raw[:,2]<=cfg.max_height)&(r>.1)
        processed=preprocess(p,cfg);groups=members(processed,cfg)
        rows=self.candidates[f.frame];by={int(c['candidate']):c for c in rows}
        if len(groups)!=len(rows):raise ValueError('Reconstructed candidate count differs from saved result')
        for j,group in enumerate(groups):
            if not np.allclose(processed[group,:2].mean(0),[float(by[j]['x_m']),float(by[j]['y_left_m'])],rtol=0,atol=1e-7):
                raise ValueError('Reconstructed candidate centroid mismatch')
        selected=int(self.frontend[i]['selected_candidate'])
        chosen=raw[mask][groups[selected]] if selected>=0 else np.empty((0,3))
        output=(raw,chosen)
        # Bounded cache keeps scrubbing responsive without retaining all point arrays twice.
        if len(self._cache)>=80:self._cache.pop(next(iter(self._cache)))
        self._cache[i]=output
        return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset');parser.add_argument('result')
    parser.add_argument('--truth',action='store_true',help='Evaluation-only truth origin and bbox')
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--trail-seconds',type=float,default=10.)
    parser.add_argument('--video',type=Path);parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--stride',type=int,default=1,help='Export every Nth frame; keeps real-time duration')
    parser.add_argument('--dpi',type=int,default=100)
    args=parser.parse_args()
    if args.video and args.snapshot:parser.error('Choose video or snapshot')
    if args.stride<1 or args.trail_seconds<0 or args.dpi<50:parser.error('Invalid stride/trail/dpi')
    data=ComparisonData(args.dataset,args.result,args.truth)
    if not 0<=args.index<len(data.frames):parser.error('index out of range')
    import matplotlib
    if args.video or args.snapshot:matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon
    from matplotlib.widgets import Slider,Button
    from matplotlib.animation import FFMpegWriter,writers
    fig=plt.figure(figsize=(12.8,8),dpi=args.dpi)
    grid=fig.add_gridspec(2,2,left=.07,right=.96,top=.87,bottom=.19,wspace=.3,hspace=.4)
    spatial=fig.add_subplot(grid[:,0]);radial=fig.add_subplot(grid[0,1]);modes=fig.add_subplot(grid[1,1])
    norm=Normalize(-1.5,1.5,clip=True)
    cloud=spatial.scatter([],[],c=[],cmap='coolwarm',norm=norm,s=10,alpha=.4,label='Raw radar (Doppler color)')
    selected=spatial.scatter([],[],facecolors='none',edgecolors='black',s=45,lw=1,label='Shared selected returns')
    stars=spatial.scatter([],[],marker='+',c='gray',s=25,label='Candidate centroids')
    rd=radial.scatter([],[],c=[],cmap='coolwarm',norm=norm,s=10,alpha=.5)
    rz,=radial.plot([],[],'ko',mfc='none',ms=9,label='Shared selected candidate')
    colors={'CV':'tab:blue','CA':'tab:orange','CTRV':'tab:green','CTRA':'tab:red','IMM':'tab:purple'}
    tracks={};mode_lines={}
    for label,model in data.models.items():
        name=label.split('_')[0];color=colors.get(name,'gray')
        style='--' if label.endswith('_ukf') else '-'
        trail,=spatial.plot([],[],style,color=color,lw=1.4,alpha=.85)
        dot,=spatial.plot([],[],'o',color=color,ms=5,label=label)
        rate,=radial.plot([],[],'D',color=color,ms=4,label=label)
        tracks[label]=(trail,dot,rate)
        if name=='IMM':
            for m in ('CV','CA','CTRV','CTRA'):
                line,=modes.plot([],[],style,color=colors[m],lw=1.3,label=label+' '+m)
                mode_lines[(label,m)]=line
    truth_dot=truth_trail=box=None
    if data.truth:
        truth_dot,=spatial.plot([],[],'kx',ms=8,mew=1.5,label='Actor-origin truth')
        truth_trail,=spatial.plot([],[],'k:',lw=1,alpha=.7)
        box=Polygon(np.zeros((4,2)),fill=False,edgecolor='black',ls='--',lw=1)
        spatial.add_patch(box)
    regions=[]
    for model in data.models.values():
        good=np.isfinite(model['state'][:,:2]).all(1)
        if good.any():regions.append(model['state'][good,:2])
    if data.truth_xy is not None:regions.append(data.truth_xy)
    if not regions:raise ValueError('No finite states to display')
    all_xy=np.vstack(regions);lo=all_xy.min(0)-6;hi=all_xy.max(0)+6
    spatial.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Radar forward x [m]',ylabel='Radar left y [m]',title='Fixed radar frame — target-region crop')
    spatial.set_aspect('equal',adjustable='box');spatial.legend(fontsize=6.5,loc='best',ncol=2)
    max_range=float(data.metadata.get('radar_attributes',{}).get('range',120))*1.05
    radial.set(xlim=(0,max_range),ylim=(-1.6,1.6),xlabel='Range [m]',ylabel='Rate [m/s]',title='Raw slant returns; planar candidate/state markers')
    radial.axhline(0,c='gray',lw=.7)
    modes.set(xlim=(0,data.times[-1]),ylim=(-.03,1.03),xlabel='Time from first sample [s]',ylabel='Mode probability',title='IMM probabilities (history revealed to current frame)')
    cursor=modes.axvline(0,c='gray',lw=.8)
    if mode_lines:modes.legend(fontsize=6.5,ncol=2)
    else:modes.text(.5,.5,'No IMM output in this comparison',transform=modes.transAxes,ha='center')
    for ax in (spatial,radial,modes):ax.grid(alpha=.2)
    title=fig.suptitle('');note=fig.text(.07,.125,'',fontsize=8)
    fig.text(.07,.095,'Blue radar returns: approaching | red: receding | zero Doppler retained | truth overlay never changes tracks',fontsize=8)
    interactive=not (args.video or args.snapshot)
    slider=button=None;playing=False
    if interactive:
        slider=Slider(fig.add_axes([.18,.04,.6,.025]),'Frame index',0,len(data.frames)-1,valinit=args.index,valstep=1)
        button=Button(fig.add_axes([.83,.025,.1,.05]),'Play')
    else:
        fig.text(.07,.04,'Saved estimator output replay — shared CV-based associations; visible-surface reference differs from actor origin.',fontsize=8)
    def draw(index):
        i=int(index);f=data.frames[i];raw,chosen=data.geometry(i);front=data.frontend[i]
        cloud.set_offsets(raw[:,:2]);cloud.set_array(f.points[:,3])
        selected.set_offsets(chosen[:,:2])
        cs=data.candidates[f.frame]
        stars.set_offsets(np.array([[float(c['x_m']),float(c['y_left_m'])] for c in cs]).reshape(-1,2))
        rd.set_offsets(f.points[:,[0,3]]);rd.set_array(f.points[:,3])
        if int(front['selected_candidate'])>=0:rz.set_data([float(front['selected_range_m'])],[float(front['selected_rate_mps'])])
        else:rz.set_data([],[])
        start=int(np.searchsorted(data.times,max(0,data.times[i]-args.trail_seconds)))
        status=[]
        for label,model in data.models.items():
            trail,dot,rate=tracks[label];x,y,vx,vy=model['state'][i];rows=model['rows']
            trail.set_data(model['state'][start:i+1,0],model['state'][start:i+1,1]);dot.set_data([x],[y])
            r=np.hypot(x,y)
            if np.isfinite(r) and r>0:rate.set_data([r],[(x*vx+y*vy)/r])
            else:rate.set_data([],[])
            status.append(rows[i]['status'])
        for (label,m),line in mode_lines.items():
            line.set_data(data.times[:i+1],[float(r['mode_'+m]) for r in data.models[label]['rows'][:i+1]])
        cursor.set_xdata([data.times[i],data.times[i]])
        if data.truth:
            truth_dot.set_data([data.truth_xy[i,0]],[data.truth_xy[i,1]])
            truth_trail.set_data(data.truth_xy[start:i+1,0],data.truth_xy[start:i+1,1])
            box.set_xy(bbox_xy(data.truth[i],data.metadata))
        title.set_text(f'Radar + saved model tracks | t={data.times[i]:.2f}s | frame {f.frame} | index {i}/{len(data.frames)-1}')
        note.set_text(f'{len(raw)} raw returns | {len(chosen)} selected returns | frontend: {front["status"]} | '
                      f'model status: {status[0] if len(set(status))==1 else "mixed (inspect CSV)"} | trails: {args.trail_seconds:g}s')
        if interactive:fig.canvas.draw_idle()
    draw(args.index)
    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.snapshot,dpi=args.dpi);plt.close(fig);print('Saved:',args.snapshot);return
    if args.video:
        if not writers.is_available('ffmpeg'):raise RuntimeError('MP4 export needs ffmpeg on PATH; interactive viewer does not')
        if not np.allclose(np.diff(data.times),np.median(np.diff(data.times)),rtol=0,atol=1e-5):
            raise ValueError('Fixed-FPS export requires regular timestamps')
        indices=list(range(0,len(data.frames),args.stride))
        fps=1/(float(np.median(np.diff(data.times)))*args.stride)
        args.video.parent.mkdir(parents=True,exist_ok=True)
        writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=1600,
                           extra_args=['-pix_fmt','yuv420p','-movflags','+faststart'])
        print(f'Exporting {len(indices)} frames at {fps:.3f} fps; duration approximately {len(indices)/fps:.2f}s',flush=True)
        with writer.saving(fig,str(args.video),args.dpi):
            for k,i in enumerate(indices):
                draw(i);writer.grab_frame()
                if k%50==0:print(f'Export {k}/{len(indices)} (source index {i})',flush=True)
        plt.close(fig);print('Saved:',args.video);return
    def pause():
        nonlocal playing
        playing=False;button.label.set_text('Play')
    def toggle(_=None):
        nonlocal playing
        if playing:pause()
        else:
            if int(slider.val)==len(data.frames)-1:slider.set_val(0)
            playing=True;button.label.set_text('Pause')
        fig.canvas.draw_idle()
    def step():
        if not playing:return
        i=int(slider.val)
        if i==len(data.frames)-1:pause();return
        slider.set_val(i+1)
    def key(e):
        if e.key in (' ','space'):toggle()
        elif e.key in ('left','right'):
            pause();slider.set_val(np.clip(int(slider.val)+(1 if e.key=='right' else -1),0,len(data.frames)-1))
    slider.on_changed(draw);button.on_clicked(toggle);fig.canvas.mpl_connect('key_press_event',key)
    timer=fig.canvas.new_timer(interval=max(1,int(1000*np.median(np.diff(data.times)))))
    timer.add_callback(step);timer.start()
    print('Space/play: toggle; arrows: step; slider: seek. Interactive timing is approximate.')
    plt.show();timer.stop()

if __name__=='__main__':main()
