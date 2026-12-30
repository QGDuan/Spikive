"""Strict held-environment semantic readouts on fixed geometry; post-hoc audit only."""
from s11_data import *
from s11_eval import clicked,score,summary
from s11_mlp import munpack
def xeval(tag):
    raw=R/'models/semcross'
    web=17 if tag.startswith('W17')else tag in ('WZ','Wadaptive')
    rows=[]
    for s in SC:
        for t in TE:
            x=field(s,t,web)
            name=f'{s}-{t}.bin'
            p={'naive':unroll((M/'naive'/name).read_bytes()),'transfer':unroll((M/'transfer'/name).read_bytes()),
              'centered':unroll((raw/'linear'/name).read_bytes())}
            U,V=munpack((raw/name).read_bytes())
            for i,seed,ids in clicked(s,t,tag):
                z=x[ids];z=z[np.any(z!=0,1)]
                a=np.r_[1.,z.mean(0,dtype='f8') if len(z)else np.zeros(32)]
                outputs={k:unit(a@W)for k,W in p.items()}
                outputs['cross_mlp']=unit(np.r_[a,np.maximum(0.,a@U)]@V)
                for k,y in outputs.items():
                    r=score(s,t,'own',tag,k,i,seed,ids,len(z),y,np.zeros(1152))
                    rows.append(r)
    out=summary(rows)
    for r in out:r.pop('removed_context')
    for r in rows:r.pop('alt_rank')
    csvout(tag+'_cross',rows);csvout(tag+'_cross_summary',out)
    for t in TE:
        a=[r for r in out if r['teacher']==t and r['scene']=='all']
        b=[r for r in out if r['teacher']==t and r['scene']=='without_scan24']
        print(tag,t,' '.join(f"{x['method']}={x['top1']}/{x['top3']}/{y['top1']}"for x,y in zip(a,b)),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:xeval(tag)
