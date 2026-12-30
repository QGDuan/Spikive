import csv,sys
from pathlib import Path
def scores(tag):
 u=list(csv.DictReader(open('metrics/p11_'+tag+'_views.csv',encoding='utf-8-sig')))
 return {(r['teacher'],r['scene'],r['name']):r for r in u if r['click']=='0' and r['direction']=='A' and r['source']=='True'}
ds=[scores(i)for i in sys.argv[1:]]
for (t,sc,name),r in ds[0].items():
 if t!='sam1' or (sc=='scan24' and int(r['idx'])>0):continue
 print(sc,name,' | '.join(' '.join('/'.join(str(round(float(d[x,sc,name][q])*100)) for q in ('precision','recall'))for x in ('sam1','sam2','dinov3','radio'))for d in ds))
