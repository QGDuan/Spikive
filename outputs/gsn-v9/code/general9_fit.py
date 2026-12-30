"""Train disjoint-environment shared receivers. Features never receive gradients.
A seed group belongs to a single split, including its reciprocal camera probes.
No click table, test image, polygon or held-out gradients are loaded here.
"""
from general9 import *
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)
def samples(kind,t,sc):
    f=TMP/f'probes/{kind}/{t}/train6_{sc}.npz'
    with np.load(f)as data:
        x=data['x']
        ids=data['seeds'][data['group']]
        val=(ids.astype('int64')*2654435761%4294967296)%8==0
        assert not(set(ids[val])&set(ids[~val]))
        # Both folds retain only co-visible target observations.
        parts=[]
        for k in [0,1]:
            target=x[:,1-k];mask=target[:,23]>0
            assert np.all(target[mask,13]>0)
            parts.append(np.c_[x[mask,k],target[mask,20],target[mask,23],(target[mask,23]/target[mask,13]).clip(0,1),val[mask]])
    return torch.from_numpy(np.concatenate(parts).astype('f4'))

def fit(kind,t,hold,pool,epochs=16):
    dest=W/kind/t/hold
    dest.mkdir(exist_ok=True,parents=True)
    train=[sc for sc in SC if ENV[sc]!=hold]
    test=[sc for sc in SC if ENV[sc]==hold]
    assert all(ENV[s]!=hold for s in train)
    torch.manual_seed(312)
    # Estimate the conditional chance of continuation from a held-out fold.
    # Surface weights emphasize physically visible evidence.
    xall=torch.cat([pool[sc] for sc in train])
    tr=xall[:,27]==0;va=~tr
    x=xall[:,:24].contiguous()
    mean=x[tr].mean(0);std=x[tr].std(0).clamp_min(1.e-5)
    x=(x-mean)/std
    y=xall[:,24].contiguous()
    wt=xall[:,25].contiguous();wt=wt/wt[tr].mean()
    surface=xall[:,26].contiguous()
    trainidx=torch.where(tr)[0];validx=torch.where(va)[0]
    net=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=.001)
    best=float('inf');history=[]
    rand=torch.Generator().manual_seed(134)
    for e in range(epochs):
        opt.param_groups[0]['lr']=.009*(1-e/epochs)
        for ix in trainidx[torch.randperm(len(trainidx),generator=rand)].split(16384):
            a=net(x[ix])
            loss=F.binary_cross_entropy_with_logits(a[:,0],y[ix],weight=wt[ix])
            loss=loss+F.mse_loss(a[:,1].sigmoid(),surface[ix])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            logits=net(x[validx])[:,0]
            metric=float(F.binary_cross_entropy_with_logits(logits,y[validx],weight=wt[validx],reduction='sum')/wt[validx].sum())
            history.append(metric)
            if metric>=best:continue
            best=metric
            w=net[0].weight.T/std[:,None]
            bias=net[0].bias-mean@w
            out=net[2].weight[0];c=net[2].bias[0]
            raw=torch.cat((bias,w.flatten(),out,c[None])).numpy().astype('<f4')
            drift=float(torch.max(torch.abs(((xall[validx,:24]@w+bias).relu()@out+c)-logits)))
            assert drift<1.e-3
            row=dict(kind=kind,teacher=t,train=train,test=test,held=hold,ntrain=len(trainidx),nval=len(validx),epoch=e+1,
                     bce=best,drift=drift,sha256=sha(raw),prior='constant_half')
    raw.tofile(dest/'stop.bin')
    (dest/'stop.json').write_text(json.dumps(dict(row,history=history),indent=1))
    print(kind,t,hold,len(xall),round(best,5),flush=True)
def run(kind,t):
    pool={sc:samples(kind,t,sc)for sc in SC}
    for hold in list(GROUPS)+['pooled']:
        if (W/kind/t/hold/'stop.json').exists() and os.getenv('GENERAL9_RETRAIN')!='1':continue
        fit(kind,t,hold,pool)
if __name__=='__main__':run(*sys.argv[1:])
