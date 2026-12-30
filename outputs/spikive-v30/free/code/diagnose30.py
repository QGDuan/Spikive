"""Post-seal measurement of response support. No labels, score, intervention, or re-selection."""
from model30 import *
import csv
@t.inference_mode()
def run(s):
    f=Field(s);e=f.e;m=f.models['Tied']
    p=m['pair'];u=m['context'];b=m['b'];g=m['G']
    mat=e.sim(f.i,geometry(e),ALL)[:,2:]
    valid=e.f>0
    out=[]
    for group in ('predictions','extra'):
        info=U/f'metrics/{group}/{s}.json'
        if not info.exists():continue
        rows=[r for r in read(info)['events']if r['method']=='V30']
        with np.load(U/f'{group}/{s}.npz')as z:
            fires=z['V30']
            counts={k:np.unpackbits(z[k],axis=1,count=f.n).sum(1)for k in z.files}
        for r in rows:
            seed=r['seed'];q=r['q']
            a,_=prompt(e,f.i,seed)
            z=r['scale_z']*f.sd
            wide=f.wide[seed];delta=.25*(wide-f.pop)
            c=.5*(wide+f.null+f.sd)+delta
            bias=b+p*(a-c)+u*z
            bias[~valid]=-1000.
            ids=gpu(np.unpackbits(fires[q],count=f.n).astype(bool))
            assert ids[seed].item()
            ids[seed]=False
            assert not (bias[ids]+g<0).any()
            valid_w=mat[seed]>-2
            d=dict(group=group,scene=s,seed=seed,n=f.n,observed=int(valid.sum()),seed_views=int((e.obs[seed]>=0).sum()),
                   wide_valid=int(valid_w.sum()),wide=float(wide),wide_mean=float(f.pop),null=float(f.null),sd=float(f.sd),scale_z=r['scale_z'],
                   center_delta=float(delta),offset=float(b-p*c+u*z),bound=float(g),positive=int((bias>=0).sum()),
                   reachable_by_gain=int((bias+g>=0).sum()),n_selected=int(ids.sum())+1,
                   nonnegative_bias_fired=int((bias[ids]>=0).sum()),requires_current=int((bias[ids]<0).sum()),requires_history=r['cross'],
                   **{k+'_fired':int(v[q])for k,v in counts.items()})
            assert d['requires_current']+d['nonnegative_bias_fired']==d['n_selected']-1
            assert d['requires_current']>=d['requires_history']
            assert d['n_selected']==d['V30_fired']
            out.append(d)
    print(s,len(out),flush=True)
    return out
if __name__=='__main__':
    gpu_setup()
    full=[]
    for s in all_scenes:
        full+=run(s)
        t.cuda.empty_cache()
    with (U/'qa/support.csv').open('w')as w:
        csvf=csv.DictWriter(w,list(full[0]))
        csvf.writeheader();csvf.writerows(full)
