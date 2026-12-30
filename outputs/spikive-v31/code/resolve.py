"""Map locked sensor clicks to V31 rows exactly once. No regions or test targets are read."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from layers import *
def main(batch):
 src=T/'judge';prefix=''if batch=='main'else 'extra-'
 label='main' if not prefix else 'extra'
 dest=src/f'{prefix}new-seeds.json'
 root=src/('extra'if prefix else'')
 while not (root/'rays.json').exists()or not(root/'seeds.json').exists():time.sleep(5)
 rays=js(root/'rays.json');ref=js(root/'seeds.json')
 assert set(rays)==set(ref)
 done={};data={};total=[]
 while len(done)<len(ref):
  for s,rows in rays.items():
   if s in done:continue
   if s.startswith('d_')and not Path((_sp_data + '/spikive-v31/final'),s,'sam2.json').is_file():continue
   assert [r['seed']for r in rows]==ref[s]
   old=resolve(s,rows,'old',True)
   assert [r['peak']for r in old['picks']]==ref[s],s
   new=resolve(s,rows,'final',True)if s.startswith('d_')else old
   data[s]=dict(before=old,after=new)
   out=[r['id']for r in new['picks']]
   done[s]=out
   for i,(a,b) in enumerate(zip(old['picks'],new['picks'])):
    total.append(dict(scene=s,i=i,baseline=a['peak'],first=a['id'],newpeak=b['peak'],result=b['id'],oldobs=a['prior'],newobs=b.get('obs',0),oldshift=a['peakOffset'],newshift=b.get('offset',None),ms=b.get('ms')))
   print(s,len(rows),sum(a!=b for a,b in zip(ref[s],out)),sum(i<0 for i in out),flush=True)
   save(T/f'metrics/{label}-picks/{s}.json',data[s])
  if len(done)<len(ref):time.sleep(4)
 table(T/f'metrics/{label}-picks.csv',total)
 save(dest,{s:done[s]for s in ref})
if __name__=='__main__':main(sys.argv[1])

