"""V9 frozen 3D receiver experiments. No annotations are visible to fitting."""
import numpy as np
import os,sys,hashlib,ctypes as ct,tempfile,csv,json,time,gc
from pathlib import Path
import base8 as b
import export8 as E
import click8 as cli
import fast8,eval6 as ev
import torch
from table6 import read,write
from scipy.special import expit

H=Path(__file__).resolve().parents[1]
W=H/'models/general9'
ROOT=H/'general9'
MET=H/'metrics'
TMP=Path('/dev/shm/gsn9/general')
T=E.ARMS[1:]
SC=E.SCENES
GROUPS={'room_lounge':('room','lounge'),**{s:(s,) for s in SC if s not in ('room','lounge')}}
ENV={s:g for g,k in GROUPS.items()for s in k}
assert b.TMP.resolve()==TMP
def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else np.ascontiguousarray(x)).hexdigest()

def neutral():
    dest=W/'neutral'
    dest.mkdir(exist_ok=True)
    x=np.zeros(321,'<f4');x[16:32]=1
    f=dest/'selector.bin'
    if not f.exists():
        p=f.with_suffix(f'.{os.getpid()}.part')
        x.tofile(p);p.replace(f)
    assert np.array_equal(x,np.fromfile(f,'<f4'))
    return dest

def load(sc,t,kind='fixed',z=None):
    if z is None:z=b.j.Decoder(sc,training=True,threads=4)
    assert z.sc==sc
    if kind=='fixed':
        _,a=E.restore(sc,t)
        f=np.ascontiguousarray(a[:,61:93])
        assert sha(f)==E.receipt(sc,t)['feature_sha256']
    elif kind=='local':
        f=np.load(TMP/f'features/{sc}_{t}.npy')
        doc=json.loads((W/f'local/{sc}_{t}.json').read_text())
        assert sha(f)==doc['feature']
    else:raise ValueError(kind)
    z.params={};z.prompts=None
    b.data.rebind(z,f)
    z.f.f.flags.writeable=False
    z.frozen_sha=sha(z.f.f)
    doc=json.loads((b.MODELS/f'{t}_refine_cascade/surface_{sc}.json').read_text())
    if kind=='fixed':assert z.frozen_sha==doc['semantics']
    if kind=='local':z.p.model[0].fill(1)
    assert sha(z.p.remote)==doc['graph'] and sha(z.p.buf)==doc['tokens'] and sha(z.surface)==doc['surface']
    z.prompts=fast8.Anchor(z,neutral(),True)
    return z

def get_seeds(sc,t,source='fixed'):
    rows=ev.tasks(sc);v='rgb' if source=='local' else t
    file=TMP/f'seed_{sc}_{v}.npy'
    if file.exists():seeds=np.load(file)
    else:
        _,a=E.restore(sc,v)
        queries=[tuple(q[k]for k in ('src','x','y'))for q in rows]
        picks=cli.pick_maps(sc,a,queries)
        seeds=np.asarray([picks[q] for q in queries],'<i4')
        path=file.with_suffix(f'.{os.getpid()}.part')
        with path.open('wb')as f:np.save(f,seeds)
        path.replace(file)
    mode='rgb' if source=='local' else 'teacher'
    record=next(r for r in ev.read_csv(b.MET/'delivery8_audit.csv')if r['method']==t and r['scene']==sc and r['geometry']==mode)
    assert len(seeds)==len(rows)and sha(seeds)==record['seed_sha']
    return seeds

def save(sc,t,tag,ids,seeds,timings):
    dest=ROOT/f'ids/{sc}_{t}_{tag}.npz'
    with dest.with_suffix('.part').open('wb')as f:
        np.savez_compressed(f,ids=np.concatenate(ids).astype('<i4'),offsets=np.r_[0,np.cumsum([len(i)for i in ids])].astype('<i8'),seeds=seeds,
                            ms=timings[:,0],cpu_ms=timings[:,1],layers=timings[:,2].astype('<i4'),blocked=timings[:,3].astype('<i4'))
    dest.with_suffix('.part').replace(dest)

def benchmark(z,t,seeds,tag,mode=1):
    sel=[];times=[]
    z.clicks([int(seeds[0])],'joint',1,mode=mode)
    for seed in seeds:
        a=time.thread_time_ns();w=time.perf_counter_ns()
        ids=z.clicks([int(seed)],'joint',1,mode=mode)[0]
        ms=(time.perf_counter_ns()-w)/1e6;cpu=(time.thread_time_ns()-a)/1e6
        assert (seed==-1 and not len(ids))or (seed>=0 and len(ids)>0 and seed==ids[0])
        sel.append(ids)
        times.append((ms,cpu,len(z.trace[0]),int(z.trace[0][:,1].sum())))
    assert not z.f.f.flags.writeable and sha(z.f.f)==z.frozen_sha
    save(z.sc,t,tag,sel,seeds,np.asarray(times))
    return sel

def probes(z,t,kind):
    dest=TMP/f'probes/{kind}/{t}'
    dest.mkdir(parents=True,exist_ok=True)
    name=dest/f'train6_{z.sc}.npz'
    if not name.is_file():b.j.probe(z.sc,dest=dest,decoder=z)
    assert not z.f.f.flags.writeable and sha(z.f.f)==z.frozen_sha

def prepare(sc):
    import reliability8 as rel
    z=None
    for t in T:
        z=load(sc,t,'fixed',z)
        probes(z,t,'fixed')
        seeds=get_seeds(sc,t)
        z.prompts=fast8.Anchor(z,b.MODELS/f'{t}_refine',True)
        z.params['joint']=np.fromfile(b.MODELS/f'{t}_refine_cascade/stop.bin','<f4')
        a=benchmark(z,t,seeds,'A')
        rel.bind(z,t)
        c=benchmark(z,t,seeds,'B',11)
        print(sc,t,len(a),len(c),flush=True)
        z.prompts=None
    del z;gc.collect()

if __name__=='__main__':
    for sc in sys.argv[1:]or SC:prepare(sc)
