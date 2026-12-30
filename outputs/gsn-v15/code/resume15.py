"""Recover a complete dense arm after an interruption during the fixed twin.
Replay and check the shared prefix, retain the original dense checkpoint and its scores."""
from train15 import *
def recover(sc,t):
    tag=job(sc,t);dst=Z/f'metrics/{tag}_train.json'
    assert not dst.exists() and not (R/f'fixed/{sc}/{t}.json').exists()
    d=prepare(sc);start=time.monotonic();src=V/f'ply/{sc}/{t}.ply'
    h,x=ply(src);ref=meta(src);n=len(x)
    assert sha(src.read_bytes())==ref['ply_sha']
    pm=R/f'ply/{sc}/{t}.ply';info0=meta(pm)
    assert sha(pm.read_bytes())==info0['ply_sha']and info0['source']==ref['ply_sha']
    rows=read(Z/f'metrics/{tag}_rgb.csv');events=read(Z/f'metrics/{tag}_progress.csv')
    assert set(v['stage']for v in rows)=={'U14','D15'} and events[-1]['arm']=='D15'and int(events[-1]['iteration'])==STEPS
    bh=[e for e in events if e['arm']=='both']
    log=(Z/'logs/train.log').read_text().splitlines()
    marker=sc+' '+t+' split '
    splits=[ast.literal_eval(z[len(marker):])for z in log if z.startswith(marker)][-2:]
    assert len(splits)==2
    parent=np.load(pm.with_suffix('.parent.npy'))
    assert sha(parent)==info0['parent_sha']
    for j,s in enumerate(splits):
        assert s['parent_sha']==sha(parent[n+j*(n//12):n+(j+1)*(n//12)].astype('<i8'))
    m=from_ply(src,3);torch.cuda.reset_peak_memory_stats()
    replay=[];score=phase(m,d,0,CUTS[0],True,sc,t,'replay',replay)
    assert len(replay)==len(bh)
    diff=max(abs(float(a['loss'])-b['loss'])for a,b in zip(bh,replay))
    print('prefix absolute maximum loss difference',diff)
    assert diff<1e-5
    for lo,hi in zip(CUTS,CUTS[1:]):phase(m,d,lo,hi,False,sc,t,'X15',events)
    measure(m,d,sc,t,'X15',STEPS,rows)
    y=matrix(x,m);assert np.array_equal(x[:,61:],y[:,61:])and np.array_equal(x[:,9:54],y[:,9:54])
    save(R/'fixed',sc,t,h,y,None,dict(source=ref['ply_sha'],steps=STEPS,arm='X15'))
    dump(Z/f'metrics/{tag}_rgb.csv',rows);dump(Z/f'metrics/{tag}_progress.csv',events)
    info=dict(scene=sc,teacher=t,seconds=time.monotonic()-start+sum(max(float(r['seconds'])for r in events if r['arm']=='D15'and int(r['phase_start'])==lo)for lo in CUTS[:-1]),
          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,train=d.train,held=d.held,teacher_views=d.teachers,rate_radius=d.radius,
          order_sha=sha(np.array(d.order,'<i4')),schedule=CUTS,steps=STEPS,source=ref,splits=splits,
          recovered_fixed_twin=True,replay_prefix_max_abs_loss=diff,elapsed_note='Estimate using original dense step timers and fixed replay. Memory figure covers replay.')
    dst.write_text(json.dumps(info,indent=1));print('DONE',tag,round(info['seconds'],3))
if __name__=='__main__':
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(6550*2**20/torch.cuda.get_device_properties(0).total_memory)
    recover(*sys.argv[1:])
