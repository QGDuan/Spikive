"""Collect completed range downloads and report deterministic coordinate checks."""
import json,sys,time
from verify import one,check,five,P,out,save,write_csv,sha
def collect(wait=0):
 end=time.time()+wait
 seen=set()
 while True:
  for s in five:
   folder=P/s
   if not (out/s/'images.bin').is_file() or s in seen:continue
   if not (folder/'camera.json').is_file():one(s)
   if not (folder/'checks.json').is_file():check(s)
   seen.add(s);print('ready',s,flush=True)
  if len(seen)==len(five):break
  if time.time()>end:print('waiting',set(five)-seen,flush=True);return
  time.sleep(3)
 rows=[];checks={}
 for s in five:
  path=P/s;info=json.loads((path/'metrics.json').read_text());v=json.loads((path/'checks.json').read_text())
  camera=json.loads((path/'camera.json').read_text());checks[s]=v;assert v['release_sha']==sha(path/'camera.json')
  row=dict(scene=s,registered=info['registered'],train=info['train'],protected=info['held']+info['unused'],n_fit=info['fit']['n'],new=info['new'],native_width=camera['native_size'][0],native_height=camera['native_size'][1],scale=info['scale'],training_radius=info['radius'])
  for level in ['fit','blocked_cv','protected_eval']:
   for k in ['angle_deg','center_over_radius_pct','trans_parallax_deg_2r','proj_2r_px864','proj_2r_px_native']:
    for qq in ['p50','p95']:row[level+'_'+k+'_'+qq]=info[level][k][qq]
  rows.append(row)
 write_csv(P/'summary.csv',rows);save(P/'verified.json',checks)
 print('TOTAL',{k:sum(row[k] for row in rows)for k in ['registered','train','protected','n_fit','new']},flush=True)
if __name__=='__main__':collect(int(sys.argv[1]) if len(sys.argv)>1 else 0)
