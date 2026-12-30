"""Use the original W14 fit and fusion on a bank of arbitrary length. No evaluator import."""
from bank30 import *
import inspect,time
legacy.K=K;legacy.M=M;legacy.plan=dense;legacy.scenes=scenes
import synapses as st
assert st.K==K and st.f.R==K
assert st.f.plan==dense
fn=inspect.getsource(st.syn.train)
assert fn.count('range(15)')==3
fn=fn.replace('range(15)',"range(len(plan[sc]['train']))")
exec(compile(fn,'<iteration over every training view>','exec'),st.syn.__dict__)
st.torch.cuda.set_per_process_memory_fraction(.23)
for s in scenes:
 if (K/f'ready/{s}.json').exists():continue
 for i in range(2100):
    if (M/f'rays/{s}.json').exists():break
    time.sleep(1)
 with st.torch.no_grad():st.run(s)
 st.torch.cuda.empty_cache()

