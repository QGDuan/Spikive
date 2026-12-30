"""Score only completed pure-pulse selections. This process exclusively handles the evaluation split."""
import sys,numpy as np,torch,gc,tempfile
from pathlib import Path
from table6 import read,write
import p11eval as P
P.T=('dinov3',)
def run(tags):
    free,total=torch.cuda.mem_get_info(0)
    assert free>8*1024**3
    torch.cuda.set_per_process_memory_fraction(1900*2**20/total)
    S=P.ev._runtime()
    groups={}
    gt={}
    for sc in P.v.SC:gt.update(P.audit.reference(sc))
    groups=P.stat8.indexed(gt)
    result=[];proof=[]
    with torch.no_grad():
        for sc in P.v.SC:
            with tempfile.TemporaryDirectory()as folder:
                rows,records=P.score(sc,S,tags,Path(folder))
            result+=rows;proof+=records;gc.collect();torch.cuda.empty_cache()
    old={P.audit.key(r):r for r in read(P.met/'p11_U0symmetric_views.csv')if r['teacher']=='dinov3'}
    summary=[]
    for tag in tags:
        rows=[r for r in result if r['method']==tag]
        records={P.audit.key(r):r for r in rows}
        assert len(rows)==len(records)==761 and records.keys()==old.keys()==gt.keys()
        for k,r in records.items():
            for c in ('picked','x','y','src','view','gt_px'):
                assert str(r[c])==old[k][c],(k,c)
            if tag=='V10':
                for c in ('sha256','n','fp','fn','iou'):
                    assert str(r[c])==old[k][c],(k,c,r[c],old[k][c])
        write(P.met/f'd311_{tag}_views.csv',rows)
        for group in ['all','small','large','five','B','horse','garden','scan24','scan97','plate','handle','all_projections']:
            cols=groups[group];keys=[list(gt)[i]for i in cols]
            scores=np.array([records[k]['iou']for k in keys])
            base=np.array([float(old[k]['iou'])for k in keys])
            delta=scores-base
            stats={c:np.mean([records[k][c]for k in keys])for c in ['precision','recall','n','ms','layers']}
            summary.append(dict(method=tag,group=group,num=len(cols),iou=scores.mean(),vs_v10=delta.mean(),win=int((delta>0).sum()),tie=int((delta==0).sum()),loss=int((delta<0).sum()),**stats))
        print(tag,{r['group']:round(100*r['iou'],3)for r in summary if r['method']==tag})
    write(P.met/'d311_compare.csv',summary);write(P.met/'d311_compare_proof.csv',proof)
    print('peak GPU allocated/reserved MiB',torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':run(sys.argv[1:])
