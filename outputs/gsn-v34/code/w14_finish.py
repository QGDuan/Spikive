from w14_train import *
import subprocess
def redo(tag):
 s=tag[2:];dir=T/'fit'/tag;info=load(R/'lift'/(tag+'.json'));out=R/'lift_fit'/(tag+'.json')
 def data(pref,n,d):return np.fromfile(dir/pref,n).reshape(-1,d)
 a=data('lift.base','f4',32);b=data('lift.f','f4',32)
 assert t.digest(a)==info['base']and t.digest(b)==info['hash']
 if not out.exists():
  r0=fit('lift_base',tag,data('xyz','f4',3),a,data('adj','<u4',12))
  old=R/'dense'/'time'/(tag+'_sam2.json');mat=data(tag+'.dense.adj','<u4',12)
  assert t.digest(mat)==load(old)['adj_sha']
  r1=fit('lift_dense',tag,data('dense.xyz','f4',3),b,mat)
  put(out,[r0,r1])
 subprocess.run(['node',str(H/'code/w14_try.cjs'),tag,'lift'],check=True)
if __name__=='__main__':
 todo=['d_'+s for s in (H/'code/targets.txt').read_text().split()]
 while todo:
  for tag in todo.copy():
   if not(R/'lift'/(tag+'.json')).exists():continue
   redo(tag);todo.remove(tag)
  if todo:time.sleep(4)
