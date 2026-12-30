"""Posthoc development diagnostics. This reads only historical clicks, never used in fitting."""
from fields import *
import csv
def run():
    rows=[r for r in csv.DictReader((base/'metrics/p11_W12_views.csv').open(encoding='utf-8-sig'))if r['source']=='True'and r['click']=='0'and r['direction']=='A']
    for t in os.environ.get('BF_TEACHERS','dinov3 radio').split():
        for sc in scenes:
            meta,c,W=load(sc,t,('linked',))
            src=[r for r in rows if r['scene']==sc and r['teacher']==t]
            n=np.bincount(c,minlength=K);n[0]=0
            for name in sys.argv[1:]:
                W[name]=np.fromfile(cache/f'learn/{name}/{sc}_{t}.aff','u1').reshape(K,K)
            for j,r in enumerate(src):
                a=c[int(r['picked'])]
                w=W['linked']
                if sc=='scan24' and j>5:continue
                print(sc,j,r['name'],a,round(float(r['iou'])*100),int(r['n']),n[a],*[n[x[a]>=114].sum() for x in W.values()], 'pair',*(x[a,c[int(src[min(len(src)-1,j+1)]['picked'])]] for x in W.values()),flush=True)
if __name__=='__main__':run()
