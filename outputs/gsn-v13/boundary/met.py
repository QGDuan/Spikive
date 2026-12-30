from fields import *
from return13 import *
import csv
torch.cuda.set_per_process_memory_fraction(.13)
for t in os.environ.get('BF_TEACHERS','dinov3 radio').split():
 for sc in scenes:
    meta,c,A=load(sc,t,('linked',))
    rows=[r for r in csv.DictReader((root.parent/'metrics/p11_W12_views.csv').open(encoding='utf-8-sig'))if r['source']=='True'and r['click']=='0'and r['direction']=='A'and r['teacher']==t and r['scene']==sc]
    G=edge_graph(meta,c,None)
    K=G.shape[0];W=to(A['linked'].copy()).float()/255
    S=W.square()
    A=G.sum(1)
    response=G.diagonal()/A.clamp_min(1.e-7)
    def measure(p):
        q=(A*p).sum(1)
        e=((G@p.T).T*p).sum(1)
        return (1-e/q.clamp_min(1e-6)).clip(0,1)
    p=(W>.48).float()
    q=(p*A).sum(1).clamp_min(1)
    internal=(G.diagonal()*p).sum(1)/q
    A1=measure(p)
    D=G.sum(1);G.diagonal().zero_()
    ratio=G/(D[:,None]*D[None]).clamp_min(1e-7).sqrt()
    for j,r in enumerate(rows):
        if j>4 and sc=='scan24':break
        i=c[int(r['picked'])]
        print(t,sc,r['name'],*[round(float(v[i])*100)for v in [response,internal,A1,ratio.max(1).values]],flush=True)
