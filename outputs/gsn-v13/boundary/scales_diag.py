from fields import *
import csv
for t in os.environ.get('BF_TEACHERS','dinov3 radio').split():
 for sc in scenes:
    meta,c,M=load(sc,t,('linked',))
    rows=[r for r in csv.DictReader((root.parent/'metrics/p11_W12_views.csv').open(encoding='utf-8-sig'))if r['source']=='True'and r['click']=='0'and r['direction']=='A'and r['teacher']==t and r['scene']==sc]
    n=np.bincount(c,minlength=K)
    w=M['linked'].astype('f4')/255
    q=np.load(cache/f'surface/{sc}_{t}.npz')['heat'].astype('f4')/255
    for j,r in enumerate(rows):
        if j>4 and sc=='scan24':break
        i=c[int(r['picked'])];other=c[int(rows[(j+1)%len(rows)]['picked'])]
        v=q[:,i];y=w[i]
        vol=v@n
        d=2*((v*y)@n)/((v*v+y*y)@n).clip(1)
        print(t,sc,r['name'],int(y**2@n),'vol',*vol[:5].astype(int),'dice',*np.rint(d[:5]*100).astype(int),'hit',*np.rint(v[:5,other]*100).astype(int),flush=True)
