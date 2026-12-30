"""Train on alternating partitions of camera evidence. Never open a test ray."""
from joint6 import *
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
MODEL=HERE/'models';MET=HERE/'metrics'
# Full factorial contrast. Fold observers do not see the held-out masks.
def samples(event=False):
 pairs=[];test=[];stats=[]
 for sc in SCENES:
  with np.load(TMP/f'train6_{sc}.npz')as p:
   x=p['x'];ids=p['seeds'][p['group']]
   val=(ids.astype('int64')*2654435761%4294967296)%8==0
   assert not (set(ids[val])&set(ids[~val]))
   pairs.append(x);test.append(val)
   stats.append(dict(scene=sc,observations=len(ids),seeds=len(set(ids)),validation=len(set(ids[val])),sha256=digest(x),frozen=json.loads((MODEL/f'surface_{sc}.json').read_text())['semantics']))
 (MET/'training6.json').write_text(json.dumps(stats,indent=1))
 z=np.concatenate(pairs);v=np.tile(np.concatenate(test),2)
 x=np.concatenate((z[:,0],z[:,1]));t=np.concatenate((z[:,1],z[:,0]))
 # y is an independent camera's predicted foreground probability, grouped by
 # prompt. The reciprocal fold is also a training example with the same split.
 ok=np.ones(len(t),bool) if event else (t[:,15]>0)&(t[:,13]>0)
 return tuple(torch.as_tensor(a[ok])for a in (x,t,v))
def fit(name,x,target,val):
 torch.manual_seed(312)
 surf=name in ('joint','surface','event');bdry=name in ('joint','boundary','event')
 use=list(range(8))
 if bdry:use+=list(range(8,16))
 if surf:use+=list(range(16,20))
 if surf and bdry:use+=list(range(20,24))
 # Hidden features are shared with an auxiliary estimator of observable
 # surface. The positive and negative classification gradients each receive
 # the amount of photon contribution of their own class.
 y=target[:,8]
 conf=target[:,13]
 coverage=target[:,23]/conf.clamp(min=1e-6)
 support=target[:,20]
 pos=conf*y;neg=conf*(1-y)
 if surf:
  pos=conf*coverage*support;neg=conf*coverage*(1-support)
 if name=='event':
  # The event is independently observable continuation, not latent identity.
  # Unknown visibility provides no positive observation. No post-fit product.
  pos=target[:,1]*support
  neg=1.-pos
  assert pos.min()>=0 and neg.min()>=-1.e-6
 norm=(pos+neg)[~val].mean()
 wt=(pos+neg)/norm
 y=pos/(pos+neg).clamp(min=1e-8)
 # Remove unavailable features exactly by omission, including their gradients.
 xx=x[:,use].contiguous()
 mean=xx[~val].mean(0);std=xx[~val].std(0).clamp(min=1e-6)
 xx=(xx-mean)/std
 net=nn.Sequential(nn.Linear(len(use),H),nn.ReLU(),nn.Linear(H,2))
 opt=torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=1.e-3)
 tr=torch.where(~val)[0];va=torch.where(val)[0]
 best=1e9;curve=[];epochs=18
 rng=torch.Generator().manual_seed(134)
 for epoch in range(epochs):
  for o in opt.param_groups:o['lr']=.009*(1-epoch/epochs)
  for idx in tr[torch.randperm(len(tr),generator=rng)].split(16384):
   a=net(xx[idx])
   loss=(wt[idx]*bce(a[:,0],y[idx],reduction='none')).mean()
   if surf:loss=loss+((a[:,1].sigmoid()-coverage[idx])**2).mean()
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  with torch.no_grad():
   a=net(xx[va])
   metric=float((wt[va]*bce(a[:,0],y[va],reduction='none')).sum()/wt[va].sum())
   brier=float((conf[va]*(a[:,0].sigmoid()-(y[va] if name=="event" else target[va,8]))**2).sum()/conf[va].sum())
   curve.append([epoch+1,metric,brier])
   if metric>=best:continue
   best=metric
   w=torch.zeros((D,H));w[use]=net[0].weight.T/std[:,None]
   bias=net[0].bias-mean@w[use]
   aout,bout=net[2].weight[0],net[2].bias[0]
   q=x[va[:4096]]
   err=float((a[:len(q),0]-((q@w+bias).relu()@aout+bout)).abs().max())
   assert err<1.e-4,err
   packed=torch.cat((bias,w.flatten(),aout,bout[None])).numpy().astype('<f4')
   cfg=dict(name=name,ntrain=len(tr),nvalidation=len(va),columns=use,epoch=epoch+1,val_bce=metric,val_brier=brier,compile_error=err,sha256=digest(packed))
   packed.tofile(MODEL/f'{name}.bin')
 cfg['validation']=curve
 (MODEL/f'{name}.json').write_text(json.dumps(cfg,indent=2))
 print(name,cfg['epoch'],cfg['val_bce'],cfg['val_brier'],flush=True)
if __name__=='__main__':
 data=samples()
 print('examples',data[0].shape,flush=True)
 for k in sys.argv[1:]or ARMS[1:]:fit(k,*data)
