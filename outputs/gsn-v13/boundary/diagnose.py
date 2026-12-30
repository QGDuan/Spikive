"""Descriptive diagnostics on the historical predictions, never training."""
from fields import *
import csv
def run():
    rows=[r for r in csv.DictReader((base/'metrics/p11_W12_views.csv').open(encoding='utf-8-sig'))if r['source']=='True'and r['click']=='0'and r['direction']=='A']
    for t in sys.argv[1:]:
        for sc in scenes:
            meta,c,W=load(sc,t)
            src=[r for r in rows if r['scene']==sc and r['teacher']==t]
            n=np.bincount(c,minlength=K);n[0]=0
            for j,r in enumerate(src):
                a=c[int(r['picked'])]
                w=W['linked']
                if sc=='scan24' and j>5:continue
                print(sc,j,r['name'],a,round(float(r['iou'])*100),int(r['n']),n[a],*[n[x[a]>=114].sum() for x in W.values()], 'pair',*(w[a,c[int(k['picked'])]] for k in src[:4]),flush=True)
if __name__=='__main__':run()
