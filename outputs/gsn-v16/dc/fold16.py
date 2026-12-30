"""Independent photometric follow-up, in a disjoint directory. Frozen geometry and semantic field."""
from train16 import *
import zstandard as zstd
WORK=Path(__file__).resolve().parent
Y00=0.28209479177387814
def residual_stats(m,d,views):
    num=torch.zeros_like(m._xyz);den=torch.zeros_like(m._xyz)
    for i in views:
        with torch.no_grad():
            y=rgb(d,m,i).clamp(0,1);e=d.gt[i]-y
        num+=adjoint(d,m,i,e)
        den+=adjoint(d,m,i,torch.ones_like(e))
    return num,den
def fitdc(m,d):
    # DC translation produces the same additive change under every SH view.
    num1,den1=residual_stats(m,d,d.folds[0]);num2,den2=residual_stats(m,d,d.folds[1])
    stats=torch.zeros_like(num1)
    for a,b,check in [(num1,den1,d.folds[1]),(num2,den2,d.folds[0])]:
        proposal=a/b.clamp_min(1e-12)
        for i in check:
            with torch.no_grad():
                y=rgb(d,m,i).clamp(0,1);e=d.gt[i]-y
                # Override color uses a linear front-to-back sum with zero background.
                pred=rgb(d,m,i,proposal)
                g=torch.stack([(e*pred).sum(0),(pred*pred).sum(0),torch.ones_like(e[0])])
            stats+=adjoint(d,m,i,g)
    a,b,_=stats.unbind(1)
    damping=b.mean().clamp_min(1e-12)
    central=(a.mean()/damping).clamp(0,1)
    weight=((a+central*damping)/(b+damping)).clamp(0,1)
    # Respect the empirical-Bayes pooling constraint: single-fold evidence alone
    # cannot certify a colour correction as reproducible.
    overlap=(4*den1*den2)/(den1+den2).square().clamp_min(1e-15)
    avg=(num1+num2)/(den1+den2).clamp_min(1e-12)
    change=weight[:,None]*overlap*avg
    return change,dict(weight=float(weight.mean()),central=float(central),overlap=float(overlap.mean()),
        mean_abs=float(change.abs().mean()),positive=float((a>0).float().mean()))
def one(sc,t,d):
    key=job(sc,t);start=time.monotonic()
    src=R.parent/f'ply/{sc}/{t}.ply';m=from_ply(src,3)
    ref=meta(src);assert not m._semantic.requires_grad
    dtrain=training_data(d)
    change,stats=fitdc(m,dtrain)
    with torch.no_grad():
        m._features_dc[:,0,:].add_(change/Y00)
    # Seal only changed DC bytes before held-view evaluation.
    h,x=ply(src);y=matrix(x,m)
    assert np.array_equal(y[:,:6],x[:,:6])and np.array_equal(y[:,9:],x[:,9:])
    assert np.isfinite(y).all()and sha(y[:,61:93])==ref['feature_sha']
    diff=np.ascontiguousarray(y[:,6:9].view('<u4')-x[:,6:9].view('<u4'))
    raw=diff.view('u1').reshape(len(x),3,4).transpose(1,2,0).copy()
    out=WORK/'models'/key
    out.with_suffix('.zst').write_bytes(zstd.ZstdCompressor(level=4).compress(raw))
    d0=hashlib.sha256(h);d0.update(y)
    log=dict(scene=sc,teacher=t,n=len(y),source=ref['ply_sha'],dc_sha=sha(y[:,6:9]),ply_sha=d0.hexdigest(),fold1=dtrain.folds[0],fold2=dtrain.folds[1],**stats)
    out.with_suffix('.json').write_text(json.dumps(log,indent=1))
    rows=[];measure(m,d,sc,t,'DC16',1,rows)
    dump(WORK/f'metrics/{key}.csv',rows)
    print('DONE',key,time.monotonic()-start,stats,flush=True)
if __name__=='__main__':
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(3200*2**20/torch.cuda.get_device_properties(0).total_memory)
    for s in SCENES:
        d=prepare(s)
        for t in FIELDS:
            one(s,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
