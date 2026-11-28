#!/usr/bin/env python3
"""Offline radar viewer. Reads points.csv and frames.csv ONLY (no CARLA needed).
Usage: python view_radar.py carla_data
       python view_radar.py PATH_TO_RUN --snapshot radar_frame.png --index 200
Requires numpy and matplotlib. Native CARLA axes: forward x, right y, up z.
"""
import argparse
import csv
from pathlib import Path
import numpy as np


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def load_dataset(path):
    path = Path(path).expanduser()
    if (path/'frames.csv').is_file() and (path/'points.csv').is_file():
        folder = path
    else:
        choices = sorted(p.parent for p in path.rglob('frames.csv')
                         if (p.parent/'points.csv').is_file())
        if len(choices) != 1:
            raise ValueError('Expected one dataset; pass a specific run folder. Found: '
                             + ', '.join(map(str, choices)))
        folder = choices[0]
    rows = read_csv(folder/'frames.csv')
    if not rows:
        raise ValueError('No frames in recording.')
    ids = [int(r['frame']) for r in rows]
    times = np.array([float(r['timestamp_s']) for r in rows])
    if len(set(ids)) != len(ids) or not np.all(np.isfinite(times)):
        raise ValueError('Duplicate frame IDs or invalid timestamps.')
    if len(times)>1 and not np.all(np.diff(times)>0):
        raise ValueError('Frame timestamps must be strictly increasing.')
    lookup = {frame:i for i,frame in enumerate(ids)}
    grouped = [[] for _ in ids]
    for row in read_csv(folder/'points.csv'):
        frame = int(row['frame'])
        if frame not in lookup:
            raise ValueError(f'Point belongs to unlisted frame {frame}.')
        i = lookup[frame]
        if abs(float(row['timestamp_s'])-times[i])>1e-5:
            raise ValueError(f'Timestamp mismatch in frame {frame}.')
        r,a,e,v = (float(row[key]) for key in
                   ('range_m','azimuth_rad','elevation_rad','radial_velocity_mps'))
        if not np.all(np.isfinite([r,a,e,v])) or r < 0:
            raise ValueError(f'Invalid point in frame {frame}.')
        grouped[i].append([r*np.cos(e)*np.cos(a),r*np.cos(e)*np.sin(a),
                           r*np.sin(e),r,v])
    arrays = [np.asarray(g,dtype=float).reshape(-1,5) for g in grouped]
    for row, points in zip(rows,arrays):
        if len(points)!=int(row['point_count']):
            raise ValueError(f'Point count mismatch in frame {row["frame"]}.')
    return folder, ids, times, arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',nargs='?',default='carla_data')
    parser.add_argument('--index',type=int,default=0,help='Initial zero-based frame index')
    parser.add_argument('--speed',type=float,default=1,help='Approximate playback speed')
    parser.add_argument('--vmax',type=float,default=2.5,help='Symmetric Doppler color limits')
    parser.add_argument('--snapshot',type=Path,help='Save one frame as PNG without a GUI')
    args=parser.parse_args()
    if args.speed<=0 or args.vmax<=0: parser.error('speed and vmax must be positive')
    folder,ids,times,data=load_dataset(args.dataset)
    if not 0<=args.index<len(ids): parser.error('index outside recording')
    import matplotlib
    if args.snapshot: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.widgets import Slider,Button

    print('Dataset:',folder)
    print('Frames:',len(ids),'Points:',sum(map(len,data)))
    print('Blue = approaching; red = receding (native sign observed in this dataset).')
    print('All returns retained, including zero Doppler. No object labels inferred.')
    all_points=np.concatenate(data,axis=0)
    if len(all_points):
        xmax=max(10.,float(all_points[:,0].max())*1.08)
        lateral=max(5.,float(np.abs(all_points[:,1]).max())*1.08)
        rmax=max(10.,float(all_points[:,3].max())*1.08)
        vlimit=max(args.vmax*1.2,float(np.abs(all_points[:,4]).max())*1.05)
    else:
        xmax,lateral,rmax,vlimit=80,30,80,args.vmax*1.2
    norm=Normalize(-args.vmax,args.vmax,clip=True)
    fig,(ax,rv)=plt.subplots(1,2,figsize=(12,6))
    fig.subplots_adjust(left=.08,right=.94,bottom=.25,top=.84,wspace=.35)
    xy=ax.scatter([],[],c=[],cmap='coolwarm',norm=norm,s=22,alpha=.85)
    doppler=rv.scatter([],[],c=[],cmap='coolwarm',norm=norm,s=22,alpha=.85)
    ax.scatter([0],[0],marker='^',s=75,c='black',label='Radar origin')
    ax.set(xlim=(-lateral,lateral),ylim=(0,xmax),
           xlabel='Right y [m] (negative = left)',ylabel='Forward x [m]',
           title='Top-down projection — all elevations')
    ax.set_aspect('equal',adjustable='box')
    ax.legend(loc='upper right',fontsize=8)
    rv.set(xlim=(0,rmax),ylim=(-vlimit,vlimit),xlabel='Slant range [m]',
           ylabel='Native radial velocity [m/s]',title='Range–Doppler returns')
    rv.axhline(0,color='gray',linewidth=.8)
    for a in (ax,rv): a.grid(alpha=.25)
    fig.colorbar(xy,ax=[ax,rv],fraction=.025,pad=.025,
                 label='Doppler [m/s]: blue approaching / red receding')
    title=fig.suptitle('')
    fig.text(.08,.17,'All observations shown; color saturation does not discard points.',fontsize=9)
    slider=Slider(fig.add_axes([.17,.09,.65,.035]),'Frame index',0,
                  max(1,len(ids)-1),valinit=args.index,valstep=1)
    button=Button(fig.add_axes([.84,.08,.1,.055]),'Play')
    playing=False

    def draw(index):
        i=min(int(index),len(ids)-1)
        p=data[i]
        xy.set_offsets(p[:,[1,0]])
        xy.set_array(p[:,4])
        doppler.set_offsets(p[:,[3,4]])
        doppler.set_array(p[:,4])
        title.set_text(f'Frame {ids[i]} | index {i}/{len(ids)-1} | '
                       f't = {times[i]-times[0]:.2f} s from first sample | {len(p)} returns')
        fig.canvas.draw_idle()

    def pause():
        nonlocal playing
        playing=False
        button.label.set_text('Play')

    def toggle(_=None):
        nonlocal playing
        if playing: pause()
        else:
            if int(slider.val)>=len(ids)-1: slider.set_val(0)
            playing=True
            button.label.set_text('Pause')
        fig.canvas.draw_idle()

    def advance():
        if not playing: return
        i=int(slider.val)
        if i>=len(ids)-1:
            pause(); fig.canvas.draw_idle(); return
        slider.set_val(i+1)
        if i+1<len(ids)-1:
            timer.interval=max(1,int(1000*(times[i+2]-times[i+1])/args.speed))

    def key(event):
        if event.key in (' ','space'): toggle()
        elif event.key in ('left','right'):
            pause()
            slider.set_val(np.clip(int(slider.val)+(1 if event.key=='right' else -1),0,len(ids)-1))

    slider.on_changed(draw)
    button.on_clicked(toggle)
    fig.canvas.mpl_connect('key_press_event',key)
    interval=(np.median(np.diff(times)) if len(times)>1 else .05)
    timer=fig.canvas.new_timer(interval=max(1,int(1000*interval/args.speed)))
    timer.add_callback(advance)
    draw(args.index)
    if args.snapshot:
        args.snapshot.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(args.snapshot,dpi=160)
        print('Saved:',args.snapshot)
        plt.close(fig)
    else:
        print('Play button / Space: play-pause. Left/right arrows: step. Slider: seek.')
        print('Playback is approximate; data timestamps are unchanged.')
        timer.start()
        plt.show()
        timer.stop()


if __name__=='__main__':
    main()
