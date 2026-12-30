"""Causal control: hold point count and topology fixed. Discard parameters after paired evaluation."""
from train16 import *
def fixed(sc,t,d):
    start=time.monotonic();tag=job(sc,t)
    src=V/f'ply/{sc}/{t}.ply';h,x=ply(src);ref=meta(src)
    assert sha(src.read_bytes())==ref['ply_sha']
    trial=json.loads((Z/f'metrics/{tag}_train.json').read_text())
    assert trial['source']==ref and trial['method']==METHOD
    assert trial['train']==d.train and trial['held']==d.held
    rows=[];torch.cuda.reset_peak_memory_stats()
    m=from_ply(src,3)
    base,raw,safe,info,trace=fit(m,training_data(d))
    for j,f in enumerate(info['folds']):
        c=trial['validation']['folds'][j]
        for k in ['order_sha','check','fit']:assert f[k]==c[k]
    assert not m._semantic.requires_grad and m._semantic.grad is None
    assert sha(m._semantic.cpu().numpy())==ref['feature_sha']
    apply(m,safe);measure(m,d,sc,t,'X16',COST*2,rows)
    apply(m,raw);measure(m,d,sc,t,'Xraw16',COST*2,rows)
    dump(Z/f'metrics/{tag}_fixed.csv',rows)
    report=dict(scene=sc,teacher=t,seconds=time.monotonic()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                method=METHOD,steps=COST*2,source=ref,validation=info,trace=trace)
    dst=Z/f'metrics/{tag}_fixed.json'
    dst.with_suffix('.writing').write_text(json.dumps(report,indent=1));dst.with_suffix('.writing').replace(dst)
    print('CONTROL',tag,round(report['seconds'],3))
if __name__=='__main__':
    if '--wait' in sys.argv:
        while not all((Z/f'metrics/{job(sc,t)}_train.json').exists()for sc in SCENES for t in FIELDS):time.sleep(8)
    driver=init()
    for sc in [x for x in sys.argv[1:] if x!='--wait'] or SCENES:
        todo=[t for t in FIELDS if not (Z/f'metrics/{job(sc,t)}_fixed.json').exists()]
        if not todo:continue
        d=prepare(sc)
        for t in todo:
            fixed(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
