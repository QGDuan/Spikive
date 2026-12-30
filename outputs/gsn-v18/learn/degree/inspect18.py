"""Recover and audit B17's statistical population. No evaluation, prompts or labels are read."""
from pathlib import Path
import numpy as np
import os,csv,json
import torch
import contacts16 as c
c.LIVE=Path('/dev/shm/gsn18/ply')
RAM=Path(os.environ['LEARN18'])/'degree';RAM.mkdir(exist_ok=True)
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parents[2]/'gsn-v17'
K=2048
def family_rank(x,m):
    u,ids=np.unique(x,return_inverse=True)
    mass=np.bincount(ids,weights=m,minlength=len(u))
    return (np.cumsum(mass)-.5*mass)[ids]/mass.sum()
def log_odds(p,n):
    return (.5+p).log()-(.5+(n-p).clamp_min(0)).log()
def audit(s,t,all_rows,strata,hist):
    tag=s+'_'+t
    p=PRIOR/'bias/models'/tag
    r=c.meta(p)
    assert r['scene']==s and r['teacher']==t
    with np.load(p.with_suffix('.npz')) as f:
        B=f['bias17']
    assert c.sha(B)==r['delta']
    w=c.Z/'compact/spread'/tag
    assert r['source']==c.meta(w)
    W=np.load(w.with_suffix('.npz'))['gain']
    assert c.sha(W)==r['source']['W']
    z,m,U,V=c.samples(s,t,*c.inputs(s,t))
    assert c.sha(z)==r['source']['idx']
    assert c.sha(U.cpu().numpy())==r['source']['contacts'] and c.sha(V.cpu().numpy())==r['source']['energy']
    A=U.mean(0);E2=V.mean(0)
    n=m.sum()-m
    total=A@m
    diagon=m*A.diagonal()
    sender=total-diagon
    recv=m@A-diagon
    bs=log_odds(sender,n)
    br=log_odds(recv,n)
    b0=log_odds(m@recv,m@n)
    f=torch.nn.functional.normalize(c.tensor(c.ply(c.V14(s,t))[1][:,61:93].copy()))
    center=c.tensor(c.incidence(z).T@f.cpu().numpy())/m[:,None].clamp_min(1)
    center[0]=0
    neighbor=((A*m)@center)/total.clamp_min(1.e-8)[:,None]
    d=c.rank(1-(neighbor*center).sum(1),m)
    assert c.sha(d.cpu().numpy())==r['source']['het']
    nu=(1.-(E2@m)/total.clamp_min(1.e-8)).clamp(0,1)
    change=nu[:,None]*(d[:,None]*(b0-br)[None,:]+(1-d[:,None])*(bs[:,None]-br[None,:]))
    valid=(m[:,None]*m[None,:]>0)
    valid.fill_diagonal_(False)
    seen=valid&(A>0)
    change=torch.where(seen,change,0.)
    raw=(change*32).round()
    assert np.array_equal(raw.clamp(-128,127).to(torch.int8).cpu().numpy(),B)
    assert int(seen.sum())==r['entries']
    clip=int(((raw< -128)|(raw>127)).sum())
    # Detector of zero direct support, for a separate replay after model-only auditing.
    seen=seen.cpu().numpy();valid=valid.cpu().numpy()
    seen.tofile(RAM/(tag+'.seen'))
    nonzero=B!=0
    assert not nonzero[~seen].any()
    mass=m.cpu().numpy().astype('f8')
    receiver=recv.cpu().numpy()
    n=n.cpu().numpy()
    rates=receiver/np.maximum(n,1.)
    groups=np.minimum(3,(4*family_rank(rates,mass)).astype('i'))
    b,u,h,g,decay=r['weights']
    term=r['source']['src'][0]['read14']
    limit=float(b+u*(.5/(1+np.exp(-4))-1)+h+g)
    # Peak terminal logit if all 12 immediate neighbours were in the core, each at cosine 1.
    upper=float(term[0]-term[1]+term[2]*np.log(13)+term[3])
    assert term[1]>=0 and term[2]>=0 and term[3]>=0
    rec=dict(scene=s,teacher=t,n=len(z),valid_mothers=int(mass.sum()),active_addresses=int((mass>0).sum()),
             address_pairs=int(valid.sum()),table=int(B.size),soft_pairs=int(seen.sum()),
             positive=int((B>0).sum()),negative=int((B<0).sum()),quantized_zero=int((seen&~nonzero).sum()),
             saturated_low=int((B==-128).sum()),saturated_high=int((B==127).sum()),actually_clipped=clip,
             inactive_or_self_material=int(nonzero[~valid].sum()),zero_soft_b=int(nonzero[valid&~seen].sum()),
             W_zero=int((valid&(W==0)).sum()),W_zero_observed=int((seen&(W==0)).sum()),
             W_zero_b=int((nonzero&(W==0)).sum()),W_zero_bpos=int(((B>0)&(W==0)).sum()),
             Wpos_no_soft=int((valid&~seen&(W>0)).sum()),bias_mean=float(B[seen].mean()/32),
             bias_abs=float(np.abs(B[seen].astype(float)).mean()/32),global_logit=float(b0),
             active_mass_pairs=int(mass.sum()**2-mass@mass),events=float(m@recv),
             exposed_low=int(np.min(n[mass>0])),exposed_high=int(np.max(n[mass>0])),
             post_zero_limit=limit,terminal_bound=upper,sha=c.sha(B))
    all_rows.append(rec)
    weights=mass[:,None]*mass[None,:]
    for q in range(4):
        mask=seen&(groups[None,:]==q)
        a=B[mask].astype(float)/32
        wm=weights[mask]
        ids=(groups==q)&(mass>0)
        g=dict(scene=s,teacher=t,quartile=q+1,targets=int(ids.sum()),
               mothers=int(mass[ids].sum()),rate=float(np.average(rates[ids],weights=mass[ids])),
               count=len(a),positive=int((a>0).sum()),negative=int((a<0).sum()),zero=int((a==0).sum()),
               bias_sum=float(a.sum()),abs_sum=float(np.abs(a).sum()),pairs=int(wm.sum()),
               mother_positive=int(wm[a>0].sum()),mother_negative=int(wm[a<0].sum()),
               mother_bias_sum=float(a@wm))
        strata.append(g)
    hh=np.bincount(B[seen].astype(np.int32)+128,minlength=256)
    hist.extend(dict(scene=s,teacher=t,code=k-128,n=int(n))for k,n in enumerate(hh)if n)
    print(tag,rec['soft_pairs'],rec['W_zero_b'],rec['actually_clipped'],flush=True)
def save(file,rows):
    with (HERE/file).open('w',newline='')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(1450*2**20/torch.cuda.get_device_properties(0).total_memory)
    rows=[];strata=[];hist=[]
    with torch.inference_mode():
        for s in c.SCENES:
            for t in c.FIELDS:audit(s,t,rows,strata,hist)
    save('cases.csv',rows);save('strata.csv',strata);save('histogram.csv',hist)
