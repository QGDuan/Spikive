from scoring import *
def paired(s):
 d=H/'metrics/family'/(s+'.csv')
 if d.exists():return
 a,b=[H/'qa'/k/'clicks'/s for k in ['surface','family']]
 ref,child=load(a/'done.json'),load(b/'done.json')
 assert ref['cloud']==child['cloud']
 same=all(ref['new'][k]['hits']==child['new'][k]['hits']for k in ref['new'])
 if same:
  assert ref['pred']==child['pred']
  import shutil
  d.parent.mkdir(exist_ok=True,parents=True)
  shutil.copyfile(H/'metrics/surface'/d.name,d)
  print(s,'identical',flush=True)
 else:measure(s,'family')
if __name__=='__main__':
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.16)
 todo=(H/'code/targets.txt').read_text().split()
 while todo:
  for s in todo.copy():
   if not (H/'qa/family/clicks'/('d_'+s)/'done.json').exists()or not (H/'metrics/surface'/('d_'+s+'.csv')).exists():continue
   paired('d_'+s);todo.remove(s);torch.cuda.empty_cache()
  if todo:time.sleep(5)
