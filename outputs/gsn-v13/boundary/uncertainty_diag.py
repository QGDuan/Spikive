from fields import *
import csv
for t in os.environ.get('BF_TEACHERS','dinov3 radio').split():
 for sc in scenes:
    meta,c,A=load(sc,t)
    src=[r for r in csv.DictReader((root.parent/'metrics/p11_W12_views.csv').open(encoding='utf-8-sig'))if r['source']=='True'and r['click']=='0'and r['direction']=='A'and r['teacher']==t and r['scene']==sc]
    n=np.bincount(c,minlength=K).astype('f4');n[0]=0
    ids=[c[int(r['picked'])]for r in src]
    if sc=='scan24':ids=ids[:5]
    W,P,B,L,S,H,V=[x.astype('f4')/255 for x in A.values()]
    def overlap(x,y):return 2*((x*y)@n)/(((x*x+y*y)@n).clip(1e-6))
    def rank(v):
        ix=v.argsort(kind='stable')
        q=np.empty_like(v)
        q[ix]=n[ix].cumsum()/n.sum()
        return q
    z=W**2*n
    mass=z.sum(1).clip(1)
    shape=(z**2).sum(1)/mass**2
    sal=mass/(W@n).clip(1)
    for x,i in enumerate(ids):
      print(t,sc,src[x]['name'],str(round(shape[i],2)),*[round(100*q)for q in (rank(shape)[i],n[i]/mass[i],sal[i],overlap(W,S)[i],overlap(W,L)[i],overlap(W,H)[i],overlap(W,V)[i],overlap(P,B)[i],overlap(W,W.T)[i])])
