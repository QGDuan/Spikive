"""Compare the SAM1 upscaler, learned semantic heads, and prior joint field."""
from s11_eval import *
from s11_mlp import munpack
from s11_up import source_up,outdir
from s11_ablate import pooled
def test(tags):
    rows=[];archive={}
    for s in SC:
        x,cfg=source_up(s)
        name=s+'-sam1.bin'
        H=munpack((outdir/name).read_bytes())
        methods={'local':unroll((outdir/'affine'/name).read_bytes()),'linear':unroll((outdir/'linear'/name).read_bytes()),
           'mlp':H,'raw':munpack((outdir/'raw'/name).read_bytes()),'norm':H,'post':H}
        path=R/'models/semcross'/f'{s}-sam1u.bin'
        if path.exists():
            methods['transfer']=unroll((path.parent/'linear'/path.name).read_bytes())
            methods['cross_mlp']=munpack(path.read_bytes())
        for tag in tags:
            if tag.startswith(('U0','J1')):os.environ['P11_IDS']='/dev/shm/gsn11/root/up/ids'
            else:os.environ.pop('P11_IDS',None)
            for i,seed,ids in clicked(s,'sam1',tag):
                archive[f'{s}-{i}-{tag}']=ids.astype('<u4')
                archive[f'{s}-{i}-{tag}-seed']=np.array([seed],dtype='<i4')
                ys,n=pooled(x,ids,methods)
                for how,z in ys.items():
                    r=score(s,'sam1','own',tag,how,i,seed,ids,n,z,np.zeros(1152))
                    rows.append(r)
    out=summary(rows)
    for r in out:r.pop('removed_context')
    for r in rows:r.pop('alt_rank')
    csvout('up_own',rows);csvout('up_own_summary',out)
    np.savez_compressed(LOG/'s11_up_ids.npz',**archive)
    for tag in tags:
        a=[r for r in out if r['graph']==tag and r['scene']=='all']
        b=[r for r in out if r['graph']==tag and r['scene']=='without_scan24']
        print(tag,' '.join(f"{x['method']}={x['top1']}/{x['top3']}/{y['top1']}"for x,y in zip(a,b)),flush=True)
if __name__=='__main__':
    test(sys.argv[1:]or ['U0_adaptive','U0_fixed','J1_adaptive','J1_fixed','W17adaptive'])
