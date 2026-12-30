"""Compress the *own* unsupervised 3D RADIO readout to the same point field + tiny MLP as other models."""
from s11_mlp import *
outdir=R/'models/semradio'
def make():
    index={};rows=[]
    for s in SC:
        run(s,'radio',index,rows,output=outdir)
        csvout('radio_spatial',rows)
        (outdir/'index.json').write_text(json.dumps(index,indent=2)+'\n')
def evaluate_radio(tag):
    from s11_eval import clicked,native,score,summary
    from s11_ablate import pooled
    web=17 if tag.startswith('W17')else tag in ('WZ','Wadaptive')
    rows=[]
    for s in SC:
        data=radio(s,bool(web))
        pool_mean=np.bincount(data[0],minlength=len(data[1]))@data[1]
        t='radio'
        x=field(s,t,web)
        name=f'{s}-{t}.bin'
        MLP=munpack((outdir/name).read_bytes())
        p={'local':unroll((outdir/'affine'/name).read_bytes()),
            'linear':unroll((outdir/'linear'/name).read_bytes()),
            'mlp':MLP,'raw':munpack((outdir/'raw'/name).read_bytes()),'norm':MLP,'post':MLP}
        for src in ['own','shared_sam1','seed']:
            clicks=clicked(s,t if src=='own'else 'sam1',tag)
            for i,seed,ids in clicks:
                if src=='seed':ids=np.array([seed])if seed>=0 and seed<len(x)else np.array([],dtype=int)
                z,n=native(data,ids)
                other=unit(pool_mean-np.bincount(data[0][ids],minlength=len(data[1]))@data[1])
                rows.append(score(s,t,src,tag,'native',i,seed,ids,n,z,other))
                ys,n=pooled(x,ids,p)
                for how,z in ys.items():
                    row=score(s,t,src,tag,how,i,seed,ids,n,z,np.zeros(1152))
                    rows.append(row)
    csvout(tag+'_radio',rows)
    out=summary(rows)
    for r in out:r.pop('removed_context')
    csvout(tag+'_radio_summary',out)
    display=[r for r in out if r['selection']=='own']
    a=[r for r in display if r['scene']=='all']
    b=[r for r in display if r['scene']=='without_scan24']
    print(tag,' '.join(f"{x['method']}={x['top1']}/{x['top3']}/{y['top1']}"for x,y in zip(a,b)),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='fit':make()
        else:evaluate_radio(tag)
