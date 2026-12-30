"""Train a second shared actuator only on ambiguous transitions, split by physical environment."""
from general9 import *
import reliability8 as rel
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)

def probes_rel(sc,kind):
    z=None
    for t in T:
        z=load(sc,t,kind,z)
        rel.bind(z)
        target=TMP/f'probes/{kind}/{t}/amb_{sc}.npy'
        with tempfile.TemporaryDirectory(dir=TMP/'tmp')as td:
            b.j.probe(sc,decoder=z,dest=Path(td))
            with np.load(Path(td)/f'train6_{sc}.npz')as observed,np.load(target.with_name(f'train6_{sc}.npz'))as original:
                assert all(np.array_equal(observed[k],original[k])for k in ('seeds','folds','group'))
                a=observed['x'];u=original['x']
                other=[i for i in range(24)if i not in (1,6)]
                assert np.array_equal(a[:,:,other],u[:,:,other])
                assert ((a[:,:,1]<=a[:,:,6]+1.e-6)&(a[:,:,6]<=1.)).all()
                np.save(target,a[:,:,[1,6]])
        z.prompts=None
    del z;gc.collect()

def load_train(sc,t,kind):
    target=TMP/f'probes/{kind}/{t}/amb_{sc}.npy'
    a=np.load(target)
    with np.load(target.with_name(f'train6_{sc}.npz'))as data:
        ids=data['seeds'][data['group']]
        val=(ids.astype('int64')*2654435761%4294967296)%8==0
        x=data['x']
    rows=[]
    for k in (0,1):
        other=x[:,1-k]
        q=(other[:,23]>0)&(other[:,14]>0)&(other[:,18]>0)&(a[:,k,1]>=.5)
        y=(other[q,20]*other[q,21]).clip(0,1)
        rows.append(np.c_[x[q,k],a[q,k],y,other[q,18],val[q]].astype('f4'))
    return torch.from_numpy(np.concatenate(rows))

def fit(kind,t):
    pool={s:load_train(s,t,kind)for s in SC}
    for hold in list(GROUPS)+['pooled']:
        dest=W/kind/t/hold
        doc=json.loads((dest/'stop.json').read_text())
        train=doc['train']
        assert set(train)=={s for s in SC if ENV[s]!=hold}
        if (dest/'reliability.json').exists() and os.getenv('GENERAL9_RETRAIN')!='1':continue
        stop=torch.from_numpy(np.fromfile(dest/'stop.bin','<f4'))
        raw=torch.cat([pool[s]for s in train])
        x=raw[:,:24].contiguous()
        p=((x@stop[16:400].reshape(24,16)+stop[:16]).relu()@stop[400:416]+stop[-1]).sigmoid()
        ambiguous=(p*raw[:,24]<.5)&(p*raw[:,25]>=.5)
        cpu=raw[ambiguous];x=cpu[:,:24].clone();x[:,[1,6]]=cpu[:,24:26]
        y,w,val=cpu[:,26],cpu[:,27],cpu[:,28]>0
        tr,va=torch.where(~val)[0],torch.where(val)[0]
        assert len(va)>0 and len(tr)>0
        mu,sd=x[tr].mean(0),x[tr].std(0).clamp_min(1.e-5)
        u=(x-mu)/sd;w=w/w[tr].mean()
        torch.manual_seed(312)
        net=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=1.e-3)
        best=float('inf');hist=[]
        for ep in range(18):
            opt.param_groups[0]['lr']=.009*(1-ep/18)
            for ix in tr[torch.randperm(len(tr))].split(1024):
                l=F.binary_cross_entropy_with_logits(net(u[ix]).ravel(),y[ix],weight=w[ix])
                opt.zero_grad(set_to_none=True);l.backward();opt.step()
            with torch.no_grad():
                logits=net(u[va]).ravel()
                metric=float(F.binary_cross_entropy_with_logits(logits,y[va],weight=w[va],reduction='sum')/w[va].sum())
                hist.append(metric)
                if metric>=best:continue
                best=metric
                w0=net[0].weight.T/sd[:,None]
                bias=net[0].bias-mu@w0
                out=net[2].weight[0]
                drift=float((logits-((x[va]@w0+bias).relu()@out+net[2].bias[0])).abs().max())
                assert drift<1.e-3
                result=torch.cat([bias,w0.flatten(),out,net[2].bias]).numpy().astype('<f4')
                cfg=dict(teacher=t,kind=kind,held=hold,train=train,epoch=ep+1,ntrain=len(tr),nval=len(va),val_bce=best,mean_support=float(y[tr].mean()),drift=drift,stop=doc['sha256'],sha256=sha(result))
        result.tofile(dest/'reliability.bin')
        (dest/'reliability.json').write_text(json.dumps(dict(cfg,curve=hist),indent=1))
        print(t,kind,hold,len(tr),round(best,4),flush=True)
if __name__=='__main__':
    if sys.argv[1] in SC:probes_rel(*sys.argv[1:])
    else:fit(*sys.argv[1:])
