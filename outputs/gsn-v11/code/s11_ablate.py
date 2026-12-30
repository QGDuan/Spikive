"""Evaluate nonlinear readouts without feeding vocabulary labels into fitting."""
from s11_eval import *
from s11_mlp import munpack,target
def mlp(x,p):
    u,w=p
    return w[0]+x@w[1:33]+np.maximum(0.,u[0]+x@u[1:])@w[33:]
def pooled(x,ids,params):
    samples=x[ids]
    x=samples[np.any(samples!=0,1)]
    if not len(x):return {k:np.zeros(1152)for k in params},0
    mu=x.mean(0,dtype='f8')
    out={}
    for kind,p in params.items():
        if kind in ('linear','local','transfer','naive'):out[kind]=unit(p[0]+mu@p[1:])
        elif kind=='post':
            U,W=p
            h=np.maximum(0.,U[0]+x@U[1:]).mean(0,dtype='f8')
            out[kind]=unit(W[0]+mu@W[1:33]+h@W[33:])
        elif kind=='norm':out[kind]=unit(mlp(unit(mu),p))
        else:out[kind]=unit(mlp(mu,p))
    return out,len(x)
def evaluate_mlp(tag):
    web=17 if tag.startswith('W17')else tag in ('WZ','Wadaptive')
    rows=[]
    for s in SC:
        data=radio(s,web=bool(web));pool_mean=np.bincount(data[0],minlength=len(data[1]))@data[1]
        for t in (*TE,'radio'):
            if t!='radio':
                x=field(s,t,web)
                name=f'{s}-{t}.bin'
                MLP=munpack((target/name).read_bytes())
                p={'transfer':unroll((M/'transfer'/name).read_bytes()),'local':unroll((M/name).read_bytes()),
                   'linear':unroll((target/'linear'/name).read_bytes()),
                   'mlp':MLP,'raw':munpack((target/'raw'/name).read_bytes()),'norm':MLP,'post':MLP}
            for src in ['own','shared_sam1','seed']:
                clicks=clicked(s,t if src=='own'else 'sam1',tag)
                for i,seed,ids in clicks:
                    if src=='seed':ids=np.array([seed])if seed>=0 and seed<source_n(s)else np.array([],dtype=int)
                    if t=='radio':
                        z,n=native(data,ids)
                        other=unit(pool_mean-np.bincount(data[0][ids],minlength=len(data[1]))@data[1])
                        rows.append(score(s,t,src,tag,'native',i,seed,ids,n,z,other))
                    else:
                        ys,n=pooled(x,ids,p)
                        for how,z in ys.items():
                            row=score(s,t,src,tag,how,i,seed,ids,n,z,np.zeros(1152))
                            row.pop('alt_rank');row['alt_rank']=0
                            rows.append(row)
    csvout(tag+'_ablation',rows)
    out=summary(rows)
    for r in out:
        r.pop('removed_context')
    csvout(tag+'_ablation_summary',out)
    for t in TE+['radio']:
        display=[r for r in out if r['teacher']==t and r['selection']=='own']
        a=[r for r in display if r['scene']=='all']
        b=[r for r in display if r['scene']=='without_scan24']
        print(tag,t,' '.join(f"{x['method']}={x['top1']}/{x['top3']}/{y['top1']}"for x,y in zip(a,b)),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:evaluate_mlp(tag)
