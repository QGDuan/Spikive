"""Development-only post-fit diagnostics."""
from area13 import *
import csv
torch.cuda.set_per_process_memory_fraction(.15)
torch.backends.cuda.matmul.allow_tf32=True
torch.set_num_threads(1)
for t in os.environ.get('BF_TEACHERS','dinov3 radio').split():
    for sc in scenes:
        src=[r for r in csv.DictReader((root.parent/'metrics/p11_W12_views.csv').open(encoding='utf-8-sig'))if r['source']=='True'and r['click']=='0'and r['direction']=='A'and r['teacher']==t and r['scene']==sc]
        (_,c,*_),p=profiles(sc,t)
        for r in src:
            i=c[int(r['picked'])]
            print(t,sc,r['name'],*[round(float(x[i])*100)for x in p])
