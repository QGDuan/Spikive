"""Inject checkpoint IO at completed steps. The model, proposal, loss and optimizer are unchanged."""
from pathlib import Path
import inspect,runpy,time,json
import train22 as tr
from train22 import J,R,torch,sha
here=J/'horse'
work=R/'horse'
checkpoint=work/'active.pth'
def checkpoint_record(k,ids,axis,proposed,chart,rows,meta,start):
    target=checkpoint.with_suffix('.writing')
    torch.save(dict(last=k,ids=ids,axis=axis,proposed=proposed,z=chart.z.detach(),c=chart.c.detach(),
        opt=chart.opt.state_dict(),active=chart.active,rows=rows,meta=meta,elapsed=time.monotonic()-start,
        rng=torch.cuda.get_rng_state(),wrapper=sha(Path(__file__).read_bytes())),target)
    target.replace(checkpoint)
    print('Saved progress',k,flush=True)
def resume(initial,plan):
    if not checkpoint.exists():return None
    q=torch.load(checkpoint,weights_only=True)
    assert q['wrapper']==sha(Path(__file__).read_bytes())
    assert q['meta']['script']==sha((J/'train22.py').read_bytes())
    assert q['meta']['d19']==initial and q['meta']['grids']==plan['grids']
    assert q['meta']['scene']=='horse' and q['meta']['teacher']=='sam1'
    return q
@torch.no_grad()
def recover(chart,q):
    chart.activate(q['active'])
    chart.z.copy_(q['z'])
    chart.c.copy_(q['c'])
    chart.opt.load_state_dict(q['opt'])
    torch.cuda.set_rng_state(q['rng'])
    print('Recovered step',q['last'],flush=True)
src=inspect.getsource(tr.run)
def inject(needle,replacement):
    global src
    assert src.count(needle)==1
    src=src.replace(needle,replacement)
inject('    ids,axis,proposed=choose(m,data,views)', '''    q=resume(initial,plan)
    ids,axis,proposed=choose(m,data,views) if q is None else (q['ids'],q['axis'],q['proposed'])''')
inject('    for k,v in enumerate(schedule,1):','''    last=0
    meta['recovery']=[]
    if q is not None:
        assert meta['order']==q['meta']['order']
        recover(chart,q)
        last,rows,meta=q['last'],q['rows'],q['meta']
        start=time.monotonic()-q['elapsed']
        meta['recovery'].append(last)
        del q
    for k,v in enumerate(schedule,1):
        if k<=last:continue''')
inject('        del terms,outp','''        del terms,outp
        if k%500==0 or k==15:
            meta['instrumentation']=wrapper_sha
            checkpoint_record(k,ids,axis,proposed,chart,rows,meta,start)''')
tr.__dict__.update(checkpoint_record=checkpoint_record,resume=resume,recover=recover,
                   wrapper_sha=sha(Path(__file__).read_bytes()))
exec(compile(src,'instrumented-train22','exec'),tr.__dict__)
runpy.run_path(str(J/'horse_train.py'),run_name='__main__')
