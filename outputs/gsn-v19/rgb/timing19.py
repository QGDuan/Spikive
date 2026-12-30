"""Resident color-only latency, without loading, copying, drawing, picking, or the underlying FHGS raster."""
from export19 import *
from render19 import apply_head
@torch.no_grad()
def bench():
    driver=init19();check()
    rows=[]
    for s in SCENES:
        t='sam1'
        d=trace19(s,True);v=d.held[len(d.held)//2]
        m,*_=model19(s,t)
        head=single_head(netpath(s,t).with_suffix('.npz').read_bytes(),'R19')
        p=render(d.cam[v],m,d.pipe,d.bg)
        y,a=p['render'],p['rend_alpha']
        for _ in range(5):z=apply_head(y,a,head,'R19')
        torch.cuda.synchronize()
        for j in range(25):
            st=torch.cuda.Event(enable_timing=True);en=torch.cuda.Event(enable_timing=True)
            st.record();q=apply_head(y,a,head,'R19');en.record();en.synchronize()
            assert torch.equal(z,q)
            rows.append(dict(scene=s,teacher=t,view=v,repeat=j,pixels=y.numel()//3,ms=st.elapsed_time(en)))
        del d,p,m,y,a,q,z,head
        gc.collect();torch.cuda.empty_cache()
    dump(MET/'timing.csv',rows)
    val=np.array([x['ms'] for x in rows])
    summary=dict(component='R19 incremental color head, CUDA events, resident, no raster or transfer',device=torch.cuda.get_device_name(0),
        samples=len(rows),mean_ms=val.mean(),p50_ms=np.median(val),p95_ms=np.percentile(val,95),p99_ms=np.percentile(val,99),max_ms=val.max())
    print(summary)
    (MET/'timing.json').write_text(json.dumps(summary,indent=1))
if __name__=='__main__':bench()
