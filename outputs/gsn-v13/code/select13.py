"""Compare the last, physically scaled family on the reused historical clicks.
Development only. Never import the independent fresh clicks in this step."""
from pathlib import Path
import csv,sys
M=Path(__file__).resolve().parents[1]/'metrics'
keys=['all','small','large','five','small_five','large_five','B_five','large_B_five','scan24','scan97']
models=['sam1','sam2','dinov3','radio']
def data(k):
 p=M/('p11_W12'+k+'_views.csv')
 if not p.exists(): return None
 with (M/('p11_W12'+k+'.csv')).open(encoding='utf-8-sig')as f:
    u={(v['teacher'],v['group']):float(v['iou'])*100 for v in csv.DictReader(f)}
 return [u['mean',j]for j in keys]+[u[t,'all']for t in models]
print('method',*keys,*models)
for k in ['','coupled','restore','lamina','consensus','conserve','mutual','reserve','adaptive','relative','dampen','biased','facilitate']:
    v=data(k)
    if v:print(k or 'V12',*(f'{x:.2f}'for x in v))
