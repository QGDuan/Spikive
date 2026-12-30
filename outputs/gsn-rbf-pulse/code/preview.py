"""Fast, approximate screening of candidate graphs using maximum-opacity pick IDs.
No preview number is used in final segmentation metrics."""
from score_rbf import *
from rbf_engine import Packed
import types
def prepare(sc):
    path=RUN/'scenes'/sc
    ids={t:np.load(path/'obs'/f'pick{t}.npz')['ids'] for t in PAIRS.get(sc,[23,43])}
    n=np.load(OUT/'models'/f'{sc}_field.npz')['r'].size
    if sc=='scan97': items=[('上罐','dtu',None,{t:(refs(t,a.shape)[1],refs(t,a.shape)[2]&~refs(t,a.shape)[1]) for t,a in ids.items()})]
    else:items=list(ground_truth(path,types.SimpleNamespace(v={t:[None,a.shape[1],a.shape[0]] for t,a in ids.items()})))
    bc=lambda a:np.bincount(a[a>=0],minlength=n).astype('i4')
    area={t:bc(a) for t,a in ids.items()}
    values={}
    for i,(nm,size,_,maps) in enumerate(items):
        values[i]=nm,size,[(t,gt.sum(),bc(ids[t][gt]),area[t],bc(ids[t][neg]) if neg is not None else None) for t,(gt,neg) in maps.items()]
    return [(z,values[z['idx']]) for z in cases(True) if z['scene']==sc]
def calc(data,net,method):
    for z,(nm,size,pts) in data:
        s=z['seed']
        ids,ends,reads=net.click(s) if s>=0 else (np.empty(0,'i4'),[],0)
        for t,G,H,A,N in pts:
            h=H[ids].sum();a=A[ids].sum()
            yield dict(**z,view=t,name=nm,size=size,srcview=z['src']==t,method=method,n=len(ids),waves=len(ends),reads=reads,iou=h/(a+G-h),bleed=N[ids].sum() if N is not None else 0)
def report(rows,methods):
    for m in methods:
        group=[r for r in rows if r['method']==m];gen=[r for r in group if r['size']!='dtu']
        src=[r for r in gen if r['srcview']];c=[r for r in src if not r['click']]
        dtu=[[r for r in group if r['scene']==sc] for sc in ('scan24','scan97')]
        tests=[c,*[[r for r in c if r['size']==k] for k in ['small','large']],src,[r for r in gen if not r['srcview'] and not r['click']],*dtu]
        print(m,*[round(float(np.mean([r['iou'] for r in q])),4) for q in tests],'bleed',*[int(sum(r['bleed'] for r in q)) for q in dtu],flush=True)
if __name__=='__main__':
    import sys
    rows=[]
    for sc in SCENES:
        data=prepare(sc)
        for m in sys.argv[1:]:
            rows.extend(calc(data,Packed(OUT/'models'/f'{sc}_{m}.bin'),m))
    report(rows,sys.argv[1:])
    save(RUN/'rbf'/('preview_'+sys.argv[1]+'.csv'),rows)
