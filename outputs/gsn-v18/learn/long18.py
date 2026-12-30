"""Twenty-iteration control. Keep fixed training observations and a verified five-step prefix."""
from learn18 import *
def train(sc,t):
    tag=c.job(sc,t)
    old_path=HERE/'models'/tag
    prev=c.meta(old_path)
    for k,v in prev['files'].items():assert sha((HERE/k).read_bytes())==v
    assert sha(old_path.with_suffix('.npz').read_bytes())==prev['packed']
    start=time.monotonic()
    z,obs,f,H,W,old=load(sc,t)
    assert sha(z)==prev['old_idx'] and old['W']==prev['old_W']
    z5,first=cluster(z,obs,f,H,W,5)
    assert sha(z5)==prev['idx'] and first['history']==prev['history'] and first['scatters']==prev['scatters']
    assert len(first['history'])==6 and first['history'][4]['moves']>0
    z20,second=cluster(z5,obs,f,H,W,15)
    assert second['history'][0]['explained']==first['history'][-1]['explained']
    assert second['scatters']==first['scatters']
    for item in second['history']:item['pass_id']+=5
    trace=first['history'][:-1]+second['history']
    payload,rec=solve(z20,f,H,W,None)
    with np.load(old_path.with_suffix('.npz')) as old5:
        changed={k:int(np.count_nonzero(payload[k]!=old5[k])) for k in ('codes','gain','bias17','spread')}
    rec.update(scene=sc,teacher=t,n=len(z),source=old['src'],old_idx=sha(z),old_W=old['W'],history=trace,scatters=first['scatters'])
    files=prev['files']|{'long18.py':sha((HERE/'long18.py').read_bytes()),'long18.sh':sha((HERE/'long18.sh').read_bytes())}
    rec.update(files=files,moved=int((z!=z20).sum()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
               change_5=changed,idx_5=sha(z5),prefix=prev['packed'],objective_after_5=trace[5]['explained'])
    package('long',tag,payload,rec)
    print(tag,'moved_5_20',changed['codes'],'moves_last',trace[-2]['moves'],
          'increase',round(trace[-1]['explained']-trace[5]['explained'],7),'MiB',round(rec['peak_mib']),
          's',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(3700*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.inference_mode():
        for sc in c.SCENES:
            for t in c.FIELDS:train(sc,t)
