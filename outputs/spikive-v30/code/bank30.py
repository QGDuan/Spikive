"""Densely sample independent camera evidence without modifying any descriptor, optical row or release."""
import common35 as legacy
from common35 import *
V=Path(os.environ['V']);K=Path(os.environ['K']);M=V/'metrics/masked'
A=B35/'coverage';F0=B35/'fit'
scenes=sorted(scenes,key=lambda s:-len(js(root(s)/'input.json')['train']))
def select(s):
 c=js(root(s)/'input.json');old=list(plan[s]['train']);order=sorted(c['train'],key=lambda i:c['cameras'][str(i)]['name'])
 ranks={v:i for i,v in enumerate(order)}
 used=old.copy()
 while len(used)<min(45,len(order)):
    used.append(max(order,key=lambda v:min(abs(ranks[v]-ranks[i]) for i in used)))
 assert set(used)<=set(c['train']) and not set(used)&set(c['held']+c['unused']) and len(set(used))==len(used)
 return dict(train=used,test=plan[s]['test'],files={str(i):str(i)+'.png' for i in used})
dense={s:select(s)for s in scenes}
def link(src,dst):
 dst.parent.mkdir(exist_ok=True,parents=True)
 if not dst.exists():dst.symlink_to(src)
 assert dst.samefile(src)
def prepare():
 for name in ['ready','eval/rays','eval/learn','models/time12','models/end14','gsn-v11','heat','tmp','learn','stages','input','rgb','stim','spatial','native','v12cue']:(K/name).mkdir(exist_ok=True,parents=True)
 for name in ['ply','heat/tree.so','gsn-v11/ply'] :link(A/name,K/name)
 for s in scenes:
    for v in plan[s]['train']:
      for path in [f'stim/sam2/{s}/{v}.npz',f'rgb/{s}/images_undistorted/{v}.png',f'input/grids/sam2/{s}/{v}.npz']:
        link(F0/path,K/path)
    for path in [f'heat/{s}_sam2_A_64.npz',f'eval/{s}.adj',f'models/time12/{s}_sam2.json',f'models/end14/{s}_sam2.json']:
       link(A/path,K/path)
    for arm in ['spatial','native']:
       for ext in ['idx','aff','json']:
          path=f'learn/{arm}/{s}_sam2.{ext}';link(A/path,K/path)
    save(M/f'lift/{s}.json',js(Q/f'metrics/coverage/lift/{s}.json'))
 save(K/'gsn-features/plan.json',dense)
 save(M/'plan.json',dense)
def stimulate():
 prepare()
 import inspect,stim35 as st
 st.K=K
 st.torch.cuda.set_per_process_memory_fraction(.21)
 model=st.sm.SAM2('cuda');assert not model.model.training and not any(p.requires_grad for p in model.model.parameters())
 assert digest(Path(model.checkpoint).read_bytes())=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
 src=inspect.getsource(st.fit).replace('assert len(rows)==15',"assert len(rows)==len(plan[s]['train'])")
 exec(compile(src,'<additional SAM2 training views>','exec'),st.__dict__)
 for s in scenes:
    if (K/f'input/{s}.json').exists():continue
    legacy.plan[s]=dense[s]
    st.fit(s,model);st.torch.cuda.empty_cache()
    print('stim_ready',s,len(dense[s]['train']),flush=True)
if __name__=='__main__':stimulate()

