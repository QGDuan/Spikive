"""Small native GSN interface for the eight released scenes, one instance per thread."""
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np
from rbf_engine import Packed
from focus_engine import Focus
from relay_engine import Relay

ROOT=Path(__file__).resolve().parents[1]
SCENES=('scan97','scan24','room','garden','bonsai','horse','truck','lounge')
MODES=('rbf','focus','relay')

def load(scene,mode='relay'):
    if scene not in SCENES or mode not in MODES:
        raise ValueError('unknown model')
    if sys.byteorder!='little':
        raise RuntimeError('little-endian host required')
    if mode=='rbf':
        return Packed(ROOT/f'models/{scene}_rbf.bin')
    if mode=='focus':
        return Focus(scene,cache=ROOT/f'models/{scene}_focus.npz')
    return Relay(scene)

def fnv(ids):
    h=2166136261
    for i in np.sort(ids):
        h=((h^int(i))*16777619)&0xffffffff
    return h

def verify():
    # Expected values are decoded independently in the CUDA scoring run.
    stats={}
    for mode in MODES:
        with (ROOT/f'metrics/scores_{mode}.csv').open(encoding='utf-8-sig') as f:
            rows=[x for x in csv.DictReader(f) if x['source']=='True']
        count=miss=0
        for sc in SCENES:
            network=load(sc,mode)
            for z in rows:
                if z['scene']!=sc:continue
                seed=int(z['seed'])
                ids,ends,reads=network.click(seed)
                actual=(len(ids),fnv(ids),len(ends),int(reads))
                expected=tuple(int(z[x]) for x in ('n','hash','waves','reads'))
                if actual!=expected:raise AssertionError((mode,sc,seed,actual,expected))
                if len(ids) and not (ids[0]==seed and ends[0]==1 and ends[-1]==len(ids)
                            and (np.diff(ends)>0).all() and len(np.unique(ids))==len(ids)):
                    raise AssertionError('invalid firing order')
                count+=1
                miss+=int(seed<0)
        if count!=402 or miss!=1:raise ValueError('incomplete reference file')
        stats[mode]=dict(queries=count,misses=miss,failures=0)
    return stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',choices=SCENES,default='scan97')
    p.add_argument('--mode',choices=MODES,default='relay')
    p.add_argument('--seed',type=int,help='Gaussian ID in this scene, -1 for no pick')
    p.add_argument('--save',type=Path,help='new NPZ with ids, ends and xyz in firing order')
    p.add_argument('--verify',action='store_true',help='replay all benchmark seeds')
    a=p.parse_args()
    if a.verify:
        print(json.dumps(verify(),indent=2))
        return
    if a.seed is None:
        if a.scene!='scan97':p.error('provide a seed ID from the same scene')
        a.seed=20308
    net=load(a.scene,a.mode)
    ids,ends,reads=net.click(a.seed)
    if a.save is not None:
        with np.load(ROOT/f'models/{a.scene}_focus.npz') as f, a.save.open('xb') as stream:
            np.savez_compressed(stream,scene=a.scene,mode=a.mode,seed=a.seed,ids=ids,ends=ends,xyz=f['xyz'][ids])
    print(json.dumps(dict(scene=a.scene,mode=a.mode,seed=a.seed,selected=len(ids),
          waves=len(ends),wave_sizes=np.diff(np.r_[0,ends]).tolist(),edges=int(reads),hash=fnv(ids))))
if __name__=='__main__':main()
