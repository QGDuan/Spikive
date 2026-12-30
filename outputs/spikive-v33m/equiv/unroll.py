"""Independent CPU forward layers from a frozen prompt-conditioned field.
Use binaries only as the reference. Never read image labels, holdout points or mask outputs.
Run from this directory with one BLAS thread. The row order identifies receivers, not biological time.
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import os,hashlib,csv,json,ctypes as c
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
root=Path(os.environ.get('V33M_EQUIV_OUT',base))
old=base.parent.parent/'spikive-v33'
data=Path((_sp_data + '/spikive-v33m/equiv'))
meta=json.loads((base/'source.json').read_text())
cfg=old/'learn/models/d_kitchen.json'
path=data/'d_kitchen.npz'
def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def hd(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for a in iter(lambda:f.read(2**20),b''):h.update(a)
    return h.hexdigest()
def table(rows,name):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
assert hd(cfg)==meta['cfg_sha'] and hd(path)==meta['npz_sha']
with np.load(path,allow_pickle=False) as h:
    x={k:h[k] for k in h.files}
for k,v in x.items():assert sha(v)==meta['arrays'][k]
dst=x['dst'];weight=x['weights'];n=len(dst);m=meta['m']
D=int(np.bincount(dst.ravel(),minlength=n).max())
assert dst.shape==(n,16) and np.all((weight>0)&(weight<=1)) and np.all((dst>=0)&(dst<n))
age_limit=np.iinfo('i4').max
I=c.c_int;F=c.c_float;P=c.c_void_p
solvers=[]
for v in (32,33):
    lib=c.CDLL(str(old/f'code/event{v}.so'))
    solve=getattr(lib,f'solve{v}')
    solve.argtypes=3*[I]+4*[P]+3*[F]+([P,F,P] if v==33 else [])+6*[P]
    solve.restype=I;solvers.append(solve)
def ptr(z):
    assert z.flags.c_contiguous
    return z.ctypes.data
def native(seed,b,a,d,eta,parent):
    arrived=np.full(n,age_limit,'i4'); need=np.zeros(n,'u1');ids=np.empty(n,'i4')
    tick=np.empty(n,'i4');marks=np.empty(2,'i4');seen=need.copy();blocked=need.copy()
    args=[n,16,seed,*map(ptr,(dst,weight,b,a)),m['G'],m['rho'],m['launch']]
    if parent is not None:args.extend((ptr(d),eta,ptr(parent)))
    count=solvers[int(parent is not None)](*args,*map(ptr,(ids,tick,need,marks,seen,blocked)))
    assert 0<count<=n
    arrived[ids[:count]]=tick[:count]
    history=np.zeros(n,'u1'); history[ids[:count]]=need[:count]
    proof={'ids':sha(ids[:count]),'ticks':sha(tick[:count]),'needs':sha(need[:count]),'seen':sha(seen),'block':sha(blocked),'n':count,'events':int(marks[0]),'updates':int(marks[1])}
    return arrived,history,seen,blocked,proof
def W_check():
    # Independent geometric reconstruction for all 8,310,624 directed entries.
    mx=0.;se=0.;nz=0;pos=x['pos'].astype('f8')
    for j in range(0,n,8192):
        r=slice(j,j+8192)
        v=pos[dst[r]]-pos[r,None]
        v/=np.maximum(1.e-12,np.linalg.norm(v,axis=-1,keepdims=True))
        k=(1+np.clip(v@v.transpose(0,2,1),-1,1))**3
        s=1/(1+np.exp(-m['edge']*x['link'][r].astype('f8')-m['crossW']*x['shared'][r].astype('f8')))
        w=(k@s[...,None])[...,0]/k.sum(2).clip(1.e-12)
        err=np.abs(w-weight[r])
        mx=max(mx,float(err.max()));se+=float((err**2).sum());nz+=int(np.count_nonzero(err>1e-5))
    return dict(max_error=mx,rmse=(se/weight.size)**.5,over_1e_5=nz)
def knots(K,g):
    # PWL activation on the attainable charge interval, independent of a given trace.
    j=np.arange(K+1)/K
    knots=1/(1-j*(1-(1+D)**-.5))**2-1; knots[-1]=D
    return knots,g*knots/(1+knots),g*(1-(1+D)**-.5)**2/K**2
def layer(seed,b,a,d,eta,parent,kind,observe=None):
    # Single simultaneous advance, with a scatter-based sparse matvec.
    # The current frontier is sufficient because each node discharges at most once.
    exact32=kind=='layer32';tp=np.float32 if exact32 else np.float64
    eta=tp(np.float32(eta));b=b.astype(tp,copy=False)
    gain,rho,launch=[tp(np.float32(m[k])) for k in ('G','rho','launch')]
    if isinstance(kind,int):
        u,v,bd=knots(kind,gain)
    arrival=np.full(n,age_limit,'i4');arrival[seed]=0
    memory=np.zeros(n,tp); seen=np.zeros(n,'u1');seen[seed]=1
    blocked=np.zeros(n,bool);history=np.zeros(n,'u1')
    previous=np.zeros(n,'i4');tick=0;debt=0.;fired=0
    frontier=np.array([seed],dtype='i4')
    raw=np.zeros(n,tp)
    eligible=rejected=history_links=events=0; margin=np.inf; observed=0.
    while len(frontier):
        tick+=1;fired+=len(frontier)
        debt+=d[frontier].sum(dtype=np.float64)
        adapt=eta*tp(debt/fired)
        keys=dst[frontier].ravel()
        val=(weight[frontier].astype(tp,copy=False)*a[frontier,None]).ravel()
        free=(arrival[keys]==age_limit)&~blocked[keys]&(val>0)
        keys=keys[free];val=val[free];seen[keys]=1
        eliminated=b[keys]+gain+(max(launch,tp(0)) if tick==1 else tp(0))<0
        blocked[keys[eliminated]]=True
        keys=keys[~eliminated];val=val[~eliminated];events+=len(keys)
        if not len(keys):break
        if exact32:
            # Keep first-observed order for CPU reference float32 reductions only.
            r,ind=np.unique(keys,return_index=True)
            r=r[np.argsort(ind)]
            raw[r]=0;np.add.at(raw,keys,val)
            current=raw[r]
        else:
            # A full sparse affine layer in double precision, irrespective of C++ event order.
            current=np.bincount(keys,weights=val,minlength=n)
            r=np.flatnonzero(current);current=current[r]
        history_links+=np.count_nonzero(previous[r])
        if exact32:
            memory[r]=memory[r]*np.power(rho,(tick-previous[r]).astype(tp))+current
        else:
            memory*=rho
            memory[r]+=current
        previous[r]=tick
        rr=parent[r]<=tick if parent is not None else np.ones(len(r),bool)
        rejected+=int(len(r)-rr.sum());eligible+=int(rr.sum())
        r=r[rr];current=current[rr]
        z=b[r]+(launch if tick==1 else tp(0.))-adapt
        charge=memory[r]; truth=gain*charge/(1+charge)
        if observe is not None and len(r):observe(charge,z,truth,gain)
        activation=truth
        if isinstance(kind,int):
            activation=np.interp(charge,u,v)
            if len(charge):
                assert charge.max()<=D+1.e-6
                observed=max(observed,float(np.max(np.abs(activation-truth))))
        if len(r):margin=min(margin,float(np.min(np.abs(z+activation))))
        fire=z+activation>=0
        frontier=r[fire]
        arrival[frontier]=tick
        recent=(np.interp(current,u,v) if isinstance(kind,int) else gain*current/(1+current))
        history[frontier]=(z+recent)[fire]<0
    if isinstance(kind,int):assert observed<bd+1e-12
    stats=dict(fired=fired,last_tick=int(arrival[arrival<age_limit].max()),arrivals=events,updates=int(history_links),
               tested=eligible,denied=rejected,required_memory=int(history.sum()),margin=margin,worst_delta=observed)
    return arrival,history,seen,blocked,stats
def compare(a,b):
    ma=a[0]<age_limit;mb=b[0]<age_limit
    return dict(xor=int((ma^mb).sum()),different_tick=int((a[0]!=b[0]).sum()),
             wrong_history=int((a[1]!=b[1]).sum()),wrong_seen=int((a[2]!=b[2]).sum()),
             wrong_blocked=int((a[3]!=b[3]).sum()),iou=float((ma&mb).sum()/(ma|mb).sum()))
levels=('whole','middle','part')
def inputs(seed):
    d=x[f'd{seed}'];a=x[f'a{seed}']
    assert d.min()>=0 and d.max()<=1 and a.min()>0 and a.max()<=1
    for h,level in enumerate(levels):
        lam=[0.,m['inhibit'],m['inhibit']+m['fine_local']][h]
        eta=[0.,m['adapt'],m['adapt']+m['fine_adapt']][h]
        b=x[f'b{seed}']-np.float32(lam)*d
        yield level,(seed,b,a,d,eta)
def run(case,kinds=('layer32','layer64',4,16,64,256,2048,16384)):
    seed=case['seed'];parent=None;refs={};rows=[]
    for level,args in inputs(seed):
        ref=native(*args,parent)
        assert ref[4]==case['proof'][level],(case['seed'],level,ref[4],case['proof'][level])
        refs[level]=ref;parent=ref[0]
    ideal={}
    for kind in kinds:
        parent=None
        for level,args in inputs(seed):
            trial=layer(*args,parent,kind)
            parent=trial[0];ref=refs[level]
            if kind=='layer64':ideal[level]=trial
            cmp=compare(ref,trial)
            if kind=='layer32':
                assert trial[-1]['arrivals']==ref[4]['events'] and trial[-1]['updates']==ref[4]['updates']
            other=compare(ideal[level],trial) if ideal else {}
            rows.append(dict(seed=seed,level=level,net=kind,**trial[-1],**cmp,
                fp64_iou=other.get('iou',''),fp64_dt=other.get('different_tick',''),fp64_xor=other.get('xor',''),
                bound=knots(kind,float(np.float32(m['G'])))[2] if isinstance(kind,int) else 0))
        print(seed,kind,[r['fired'] for r in rows[-3:]],[r['different_tick'] for r in rows[-3:]],flush=True)
    return rows
if __name__=='__main__':
    results=[]
    for case in meta['cases']:
        results.extend(run(case))
        table(results,'traces.csv')
    info=dict(scene=meta['scene'],n=n,edges=weight.size,max_indegree=D,check=W_check(),
        hashes={f.name:hd(f) for f in (old/'code').glob('event3[23].*')})
    print(info)
    (root/'geometry.json').write_text(json.dumps(info,indent=1)+'\n')

