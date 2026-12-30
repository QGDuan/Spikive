"""Complete re-fit with the final coordinates of THIS 32D PLY, including all priors."""
from paths import *
import ctypes as ct,importlib.util
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
BASE=R/'ref24/code'
sys.path.insert(0,str(BASE/'upstream'))
import time12 as gate,fit_terminal14 as end
dest=M/'native'; out=R/'work/native'
for d in ('adj','time12','end14','links'):(dest/d).mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True)
def module(name):
 spec=importlib.util.spec_from_file_location('prior_'+name,BASE/(name+'.py'))
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.M=dest;m.R=out;m.inputs=inputs
 return m
def rebuild(pair):
 s,t=pair;tag=s+'_'+t
 x,f,_,meta=inputs(s,t);n=len(x)
 a=cKDTree(x).query(x,k=13,workers=1)[1].astype('<u4')
 keep=a!=np.arange(n)[:,None];keep[:,-1]=keep[:,:-1].sum(1)<12
 g=a[keep].reshape(n,12)
 assert not (g==np.arange(n)[:,None]).any()
 folder=dest/'adj'/t;folder.mkdir(exist_ok=True)
 g.tofile(folder/f'{s}.adj')
 for m in (gate,end):
  m.ADJ=folder;m.DEST=dest/'time12';m.PLY=PLY
 end.target=dest/'end14'
 a=gate.run((s,t,65536,True));b=end.train14((s,t))
 assert a['adj_sha']==sha(g)==read(dest/f'end14/{tag}.json')['adj']
 mod=module('pool')
 def graph(scene,count):
  assert scene==s and count==n
  return g
 mod.adj=graph
 result=mod.pool(pair)
 return {**result,'feature':sha(f),'adj':sha(g),'xyz':sha(x),'terminal_held_bce':b['sphere']}
if __name__=='__main__':
 # share the compiled 3-D clustering code only
 (out/'work').mkdir(exist_ok=True)
 if not (R/'work/tree.so').exists():(R/'work/tree.so').symlink_to('rebuild/tree.so')
 with ProcessPoolExecutor(5)as p:rows=list(p.map(rebuild,TAGS))
 write(dest/'pool.json',rows)
 mod=module('fit');mod.torch.set_num_threads(1);mod.torch.backends.cuda.matmul.allow_tf32=False
 write(dest/'fields.json',[mod.train(*j)for j in TAGS])
