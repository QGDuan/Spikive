"""Load only spatial graph/addresses and frozen raw SAM2 value arrays. No historical W/B here."""
from pathlib import Path
import sys,time,contextlib,json
U=Path(__file__).resolve().parents[1]; V35=U.parents[1]/'gsn-v35/free'
sys.path.insert(0,str(V35/'code'))
from final35 import Current,Extra,SCENES,plan,D,predict,E,ALL,A,H,rawmatch,gpu,cpu,sha,read,hd,save,np,t,field,prompt,projection,unit,replay
all_scenes=tuple(SCENES)+tuple(plan)
def scene(s):
    if s not in all_scenes:raise ValueError('未知场景')
    predict.D=E if s in plan else D
    e=Extra(s)if s in plan else Current(s)
    m=read(V35.parent/f'current/{s}/sam2.json')
    assert m['n']==e.n and m.get('xyz_sha',sha(cpu(e.x)))==e.lock['xyz']
    assert not e.token.requires_grad and e.token.shape==(15*4096,576)
    return e
def geometry(e):
    return gpu(np.load((E if e.s in plan else D)/f'graph/{e.s}_sam2_rivals.npy'))
def random_pair(e):
    return gpu(np.random.default_rng(350285).integers(0,e.n,size=(e.n,8),dtype=np.int32))
def gpu_setup():
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(min(.28,(6350*2**20)/t.cuda.get_device_properties(0).total_memory))
    t.backends.cuda.matmul.allow_tf32=False
def pair(e):
    i=t.arange(e.n,device='cuda',dtype=t.int32)
    mat=e.sim(i,geometry(e),ALL)
    raw=e.sim(i,random_pair(e),ALL)
    r=raw[raw>-2]
    return i,mat.clamp(-1,1)[:,2:].mean(1),r.mean(),r.std(),e.sim(i,e.g,ALL)
