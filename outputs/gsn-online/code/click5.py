#!/usr/bin/env python3
"""Use stored rays or explicit GS IDs. Exports predicted 3D Gaussians, not a 2D crop.
Example: python code/click5.py horse --view 68 --xy 517 286 --xy 335 276 --dir selection
"""
import os,sys,tempfile
from pathlib import Path
os.environ.setdefault('GSN5_TMP',str(Path(tempfile.gettempdir())/'gsn5-cpu'))
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.append(str(Path(__file__).resolve().parents[2]/'gsn-adaptive/code'))
from stage5 import SCENES,OUT
from scalebatch import ScaleBatch5,_features
from batch5_source import graph_files,load_pulse
from batch5 import Batch5
from archive5 import dest,rebuild
import zipfile, argparse, json, time, numpy as np

ARMS=('v5','uniform','relief','retain','clean','input','paired','key','geo','mass')
def create(sc,threads,mode,arm='v5'):
    if arm not in ARMS or sc not in SCENES:raise ValueError('invalid scene')
    if mode=='relative':
        p=load_pulse(arm,sc,archive=True)
        f=_features(sc,p,True,arm=arm)
        _=f.views
        return ScaleBatch5(p,f,threads=threads)
    if mode=='joint':
        return Batch5(load_pulse(arm,sc,archive=True),threads=threads)
    if mode not in ('aligned_scale','shared') or arm not in ('v5','clean','uniform','relief','retain'):raise ValueError('unknown decoder')
    return ScaleBatch5.from_scene(sc,threads=threads,archive=True,arm=arm,gate='shared' if mode=='shared' else 'fold')

def run(engine,seeds):
    result=engine.clicks(seeds)
    if isinstance(engine,Batch5):return [r[0]for r in result]
    return result

def query(sc,view=None,xy=(),gs=(),threads=4,mode='aligned_scale',arm='v5'):

    seeds=list(gs)
    if xy:
        if view is None:raise ValueError('camera id required for pixel input')
        with graph_files(arm,sc,archive=True,picks_only=True) as path:
            idx=path/f'obs/pick{int(view)}.npz'
            if not idx.is_file():raise ValueError('available cameras: '+', '.join(p.stem[4:] for p in (path/'obs').glob('pick*.npz')))
            with np.load(idx) as f:
                a=f['ids']
                for x,y in xy:
                    if not (0<=x<a.shape[1] and 0<=y<a.shape[0]):raise ValueError('pixel outside camera')
                    seeds.append(int(a[y,x]))
    if not seeds:raise ValueError('provide --gs or --xy')
    engine=create(sc,threads,mode,arm)
    t=time.perf_counter()
    arrays=run(engine,seeds)
    print(sc,len(seeds),'clicks, prepared batch ms',round((time.perf_counter()-t)*1.e3,4))
    return seeds,arrays

def export(sc,folder,seeds,arrays,mode='aligned_scale',arm='v5'):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    paths=[folder/f'{sc}_{k:03d}_{s}.ply' for k,s in enumerate(seeds)]
    if any(p.exists()or p.with_suffix('.npy').exists() for p in paths):
        raise FileExistsError('choose a new export folder')
    points,lines=vertices(sc,mode,arm)
    for p,ids in zip(paths,arrays):
        with p.open('xb') as out:out.write(ply_bytes(points,lines,ids))
        np.save(p.with_suffix('.npy'),ids)
        print(len(ids),'GS',p)
def vertices(sc,mode,arm='v5'):
    with zipfile.ZipFile(dest(arm,sc)) as z:
        raw=rebuild(z)
        attrs=raw.index(b'end_header\n')+11
        lines=raw[:attrs].decode().splitlines()
        n=json.loads(z.read('success.json'))['n']
        points=np.frombuffer(raw,'<f4',offset=attrs).reshape(n,110).copy()
    assert [f'property float f_dc_{j}'for j in range(3)]==[s for s in lines if s.startswith('property float f_dc_')]
    if mode in ('aligned_scale','shared'):
        tag='' if arm=='v5' else arm+'_'
        with np.load(OUT/f'models/aligned_dc_{tag}{sc}.npz') as d:points[:,6:9]=d['dc'].reshape(n,3)
    return points,lines

def ply_bytes(points,lines,ids):
    header='\n'.join(f'element vertex {len(ids)}' if s.startswith('element vertex ')else s for s in lines)+'\n'
    return header.encode()+points[ids].tobytes()
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('scene',choices=SCENES)
    q.add_argument('--view',type=int)
    q.add_argument('--xy',nargs=2,type=int,action='append',default=[])
    q.add_argument('--gs',type=int,action='append',default=[])
    q.add_argument('--threads',type=int,choices=range(1,9),default=4)
    q.add_argument('--uniform',action='store_true',help='use the fixed 5500-step profile and shared readout')
    q.add_argument('--arm',choices=ARMS,default='v5')
    q.add_argument('--mode',choices=['joint','relative','aligned_scale','shared'])
    q.add_argument('--dir',type=Path,required=True)
    a=q.parse_args()
    if a.uniform:
        a.arm=json.loads((OUT/'metrics/uniform5_manifest.json').read_text())['scenes'][a.scene]['arm']
        a.mode='shared'
    if not a.mode:a.mode='shared' if a.arm in ('retain','relief') else 'aligned_scale' if a.arm in ('v5','clean','uniform','relief','retain') else 'relative'
    if a.mode in ('aligned_scale','shared') and a.arm not in ('v5','clean','uniform','relief','retain'):q.error('calibration is only available for calibrated models')
    seeds,arr=query(a.scene,a.view,a.xy,a.gs,a.threads,a.mode,a.arm)
    export(a.scene,a.dir,seeds,arr,a.mode,a.arm)
