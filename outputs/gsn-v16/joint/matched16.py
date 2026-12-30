"""Repeat exactly the same DC and SSIM calculation on the fixed-count control."""
from structural16 import *
sys.path.insert(0,str(WORK.parent/'dc'))
from fold16 import fitdc,Y00
def matched(sc,t,d):
    start=time.monotonic()
    tag=job(sc,t);src=V/f'ply/{sc}/{t}.ply'
    m=from_ply(src,3);train=training_data(d);ref=meta(src)
    old=json.loads((Z/f'metrics/{tag}_fixed.json').read_text())
    rows=[];torch.cuda.reset_peak_memory_stats()
    base,raw,safe,info,trace=fit(m,train)
    for i in (0,1):
        assert info['folds'][i]['order_sha']==old['validation']['folds'][i]['order_sha']
    apply(m,safe)
    change,stats=fitdc(m,train)
    b=m._features_dc.detach().clone();proposal=b.clone()
    proposal[:,0,:].add_(change/Y00)
    y,weight=joint(m,train,b,proposal)
    assert torch.isfinite(y).all() and sha(m._semantic.detach().cpu().numpy())==ref['feature_sha']
    for step,c in [('Xrepeat',b),('Xdc',proposal),('Xjoint',y)]:
        with torch.no_grad():m._features_dc.copy_(c)
        measure(m,d,sc,t,step,COST*2,rows)
    dest=WORK/f'metrics/{tag}_fixed.csv'
    dump(dest,rows)
    oldval=[r for r in read(Z/f'metrics/{tag}_fixed.csv')if r['stage']=='X16']
    repeat=[r for r in rows if r['stage']=='Xrepeat']
    error=max(abs(float(a['psnr'])-float(b['psnr']))for a,b in zip(oldval,repeat,strict=True))
    dst=dest.with_suffix('.json')
    dst.write_text(json.dumps(dict(source=ref['ply_sha'],repeat_db_error=error,
        steps=COST*2,weight=weight,stats=stats,feature=ref['feature_sha'],held=d.held,train=d.train,hash=sha(y.cpu().numpy())),indent=1))
    print('DONE',tag,time.monotonic()-start,'repeat_max_db',error)
if __name__=='__main__':
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(3900*2**20/torch.cuda.get_device_properties(0).total_memory)
    for s in SCENES[int(sys.argv[1])::2]:
        d=prepare(s)
        for t in FIELDS:matched(s,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
