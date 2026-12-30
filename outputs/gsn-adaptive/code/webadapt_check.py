"""Emit exact CPU reference data for the browser verifier, using a supplied catalog."""
import csv, json, os, sys, zlib, struct
from pathlib import Path
import numpy as np
from temporal import MODES,Temporal
from webadapt_pack import load_descriptor

def crc(a):
    return zlib.crc32(a)&0xffffffff

def graph_crc(a,n):
    return [crc(a[2:n+3]),crc(a[3+n:])]

def field_checks(models,sc,info):
    """Independent float64 direction evaluations, against the saved joint fit."""
    with np.load(models/f'{sc}_field.npz') as data:
        co=data['c'].astype(np.float64)
        radius=data['r']
    out=[]
    dr=np.random.default_rng(377)
    for seed in {p['seed'] for p in info['points'] if p['seed']>=0}:
        assert np.array_equal(info['probes'][str(seed)],np.r_[radius[seed],co[seed].ravel()])
        for u in [0.,.09,.27,.4,.8,.97,1.31,1.35,1.45,1.56,1.65,1.84]:
            d=dr.normal(size=3)
            d/=np.linalg.norm(d)
            x,y,z=d
            Y=[.28209479177387814,-.4886025119029199*y,.4886025119029199*z,-.4886025119029199*x,
               1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*z*z-x*x-y*y),
               -1.0925484305920792*x*z,.5462742152960396*(x*x-y*y)]
            kernels=np.exp(-.5*((u-np.arange(5)*.36)/.225)**2)
            rem=np.clip((1.65-u)/.3,0.,1.)
            f=(kernels@co[seed]@Y)/kernels.sum()*rem**2*(3-2*rem)
            out.append([seed,u,d.tolist(),float(np.clip(f,0.,1.))])
    return out

def check(sc,info):
    guided=info['variant']!='original'
    folder,models=load_descriptor(sc,str(info['step']) if guided else 'old')[:2]
    p=Temporal(sc,net=folder/'net' if guided else None,
               model=(folder/'net/models'/f'{sc}_temporal.bin').resolve() if guided else None)
    n=p.n
    assert n==info['n']
    seeds=[item['seed'] for item in info['points'] if item['seed']>=0]
    # Targeted overspill regression in the original reconstruction.
    if sc=='horse' and not guided:seeds.append(1966)
    seeds=list(dict.fromkeys([*seeds,0,n-1,n//3,n//2,*np.random.default_rng(992).integers(0,n,6).tolist()]))
    official={}
    coords=[]
    if guided and os.getenv('WEBADAPT_ALL')=='1':
        csv_file=Path(__file__).resolve().parents[1]/'metrics'/f'cpu_guided_{sc}.csv'
        with csv_file.open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                assert int(row['step'])==info['step'] and int(row['n_gs'])==n
                s=int(row['seed'])
                if row['method']=='adaptive':
                    coords.append([int(row[k]) for k in ('src','x','y','seed')])
                if s<0:continue
                method='same' if row['method']=='relay' else row['method']
                key=(s,method)
                current=[int(row[k]) for k in ('hash','n')]
                assert official.setdefault(key,current)==current
                seeds.append(s)
        seeds=list(dict.fromkeys(seeds))
    checks=[]
    for mode in MODES:
        for s in seeds:
            ids,ends,reads=p.click(s,mode)
            checks.append(dict(s=s,mode=mode,ids=crc(ids),ends=crc(ends),reads=reads,trace=p.trace(),
                               recorded=official.get((s,mode))))
    arrays=[*graph_crc(p.graph,n),*graph_crc(p.remote,n),crc(p.trust),crc(p.stats),crc(p.model[0]),crc(p.model[1])]
    raw=p.buf
    start=8
    for _ in range(struct.unpack_from('<I',raw,4)[0]):
        h,w,r=struct.unpack_from('<III',raw,start)
        start+=12
        for size in [w,h*(r+2),2*n,n]:
            arrays.append(crc(raw[start:start+size]))
            start+=size
    assert len(raw)==start
    picks=[]
    for cam in info['views']:
        key=f'pick{cam["id"]}.npz'
        pf=folder/'obs'/key
        pick=np.load(pf if pf.exists() else folder/key)['ids'].astype('<i4')
        picks.append(crc(pick))
    return dict(checks=checks,arrays=arrays,picks=picks,coords=coords,field=field_checks(models,sc,info))

def click_manifest(sc,info):
    assert info['variant']=='guided'
    file=Path(__file__).resolve().parents[1]/'metrics'/f'cpu_guided_{sc}.csv'
    points=[]
    with file.open(encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            if row['method']!='adaptive':continue
            assert int(row['step'])==info['step'] and int(row['n_gs'])==info['n']
            points.append(dict(seed=int(row['seed']),i=int(row['idx']),name=row['name'],size=row['size'],
                               view=int(row['src']),x=int(row['x']),y=int(row['y']),click=int(row['click']),
                               direction=row['direction'],protocol='evaluation'))
    return points

if __name__=='__main__':
    f=click_manifest if '--coords' in sys.argv else check
    print(json.dumps({sc:f(sc,info) for sc,info in json.load(sys.stdin).items()}))
