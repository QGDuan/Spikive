from pack import *
from concurrent.futures import ThreadPoolExecutor
def worker(args):
 s,arm=args
 mark=H/'parts'/('d_'+s)/'proof.json'
 if mark.is_file() and read(mark)['arm']==arm:return
 pack(s,arm)
if __name__=='__main__':
 tasks=(H/'code/targets.txt').read_text().split()
 todo={s:('sensor' if db0['surfaces']['d_'+s]['group']=='DTU' else 'surface') for s in tasks}
 while todo:
  ready=[(s,a) for s,a in todo.items() if all([ (H/'qa/features'/(s+'.json')).is_file(),(H/'metrics/surface'/('d_'+s+'.csv')).is_file(),(T/a/s/'done.json').is_file() ])]
  if ready:
   with ThreadPoolExecutor(max_workers=3)as pool:list(pool.map(worker,ready))
   for s,a in ready:del todo[s]
  if todo:time.sleep(5)
