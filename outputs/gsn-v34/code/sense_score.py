from scoring import *
if __name__=='__main__':
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15)
 todo=[('d_'+s,'sense_'+k+'_'+m)for s in (H/'code/targets.txt').read_text().split()for k in ['old','surface']for m in ['coordinate','visibility']]
 while todo:
  for s,arm in todo.copy():
   if (H/'qa'/arm/'clicks'/s/'done.json').is_file():
    print(arm,end=' ');measure(s,arm);torch.cuda.empty_cache();todo.remove((s,arm))
  if todo:time.sleep(6)
