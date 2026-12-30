"""Rebuild additional RGB/grid/response intermediates in an isolated directory when necessary."""
from bank30 import *
import inspect
import stim35 as st
import torch
backup=js(V/'metrics/retired.json');sub=Path(sys.argv[1]).resolve()
assert not sub.exists() and sub!=K and K not in sub.parents
assert set(sys.argv[2:])<=set(scenes)
sub.mkdir(parents=True)
st.K=sub
torch.cuda.set_per_process_memory_fraction(.21)
model=st.sm.SAM2('cuda')
assert digest(Path(model.checkpoint).read_bytes())=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
source=inspect.getsource(st.fit).replace('assert len(rows)==15',"assert len(rows)==len(plan[s]['train'])")
exec(compile(source,'<regenerate surplus views>','exec'),st.__dict__)
for s in sys.argv[2:] or scenes:
 legacy.plan[s]=dense[s]
 for i in dense[s]['train'][:15]:
    for p in [f'stim/sam2/{s}/{i}.npz',f'rgb/{s}/images_undistorted/{i}.png',f'input/grids/sam2/{s}/{i}.npz']:
       assert (F0/p).is_file();link(F0/p,sub/p)
 st.fit(s,model)
 assert js(sub/f'input/{s}.json')['views']==backup['frozen'][s]['views']
 print('PASS',s,flush=True)
 torch.cuda.empty_cache()
