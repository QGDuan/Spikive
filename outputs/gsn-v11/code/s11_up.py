"""SAM1 U0 legacy 32-D no PCA, bound to the exact re-exported PLY hash."""
from s11_mlp import *
outdir=R/'models/semup'
outdir.mkdir(parents=True,exist_ok=True)
def source_up(s):
    p=R/f'ply/{s}/sam1.json';q=read(p)
    assert q['n']==source(s,'sam1')['n']
    a=np.memmap(p.with_suffix('.ply'),'<f4','r',offset=q['header'],shape=(q['n'],110))[:,61:93].copy()
    assert sha(a)==q['feature_sha'] and np.isfinite(a).all()
    return a,q
def make():
    index={};rows=[]
    for s in SC:
        a,q=source_up(s)
        run(s,'sam1',index,rows,output=outdir,source_field=a,metadata=q)
        csvout('up_spatial',rows)
    (outdir/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    print('ready',len(index),flush=True)
if __name__=='__main__':make()
