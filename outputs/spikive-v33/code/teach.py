"""A small shared current readout trained against independent measurements of its firing set."""
from train import train_guard
from sense import columns,T,read,save,t,np,sys
from readout import context
import torch._dynamo  # preload PyTorch optimizer, including triton/runtime, before the data audit hook
def fit(X,Y,tr,raw):
    t.manual_seed(3300);t.set_num_threads(1)
    mu,sd=X[tr].mean(0),X[tr].std(0).clip(1e-6)
    base,std=Y[tr].mean(0),Y[tr].std(0).clip(1.e-6)
    a,b=t.Tensor(((X-mu)/sd).clip(-3.,3.)),t.Tensor((Y-raw)/std)
    net=t.nn.Sequential(t.nn.Linear(X.shape[1],32),t.nn.ReLU(),t.nn.Linear(32,16),t.nn.ReLU(),t.nn.Linear(16,8))
    opt=t.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    for _ in range(60):
        opt.zero_grad()
        loss=t.nn.functional.smooth_l1_loss(net(a[tr]),b[tr])
        loss.backward();opt.step()
    cfg=dict(steps=16,features=columns,mean=mu.tolist(),scale=sd.tolist(),base=base.tolist(),std=std.tolist(),
          layers=[[layer.weight.detach().numpy().T.tolist(),layer.bias.detach().numpy().tolist()] for layer in net if hasattr(layer,'weight')])
    return cfg,net(a).detach().numpy()*std+raw
if __name__=='__main__':
    sys.addaudithook(train_guard)
    files=sorted((T/'triple/pairs').glob('*.json'))
    rows=[i for s in files for i in read(s)['data'] if i['family']=='Nested']
    assert len(rows)==896 and all(r['mask_a']&r['mask_b']==0 for r in rows)
    xx=np.asarray([[r['x'][k]for k in columns]for r in rows])
    yy=np.stack([context(r['y'])for r in rows]);raw=np.stack([context(r['x'])for r in rows])
    pred=yy*0;ctr=pred.copy()
    # Keep original/dense reconstructions of one site together in cross-validation.
    groups=[{'d_dtu_24':'scan24','d_room':'living','room':'living','lounge':'living'}.get(r['scene'],r['scene'].removeprefix('d_').lower())for r in rows]
    idx=np.asarray([sorted(set(groups)).index(s)%5 for s in groups])
    for k in range(5):
        _,p=fit(xx,yy,idx!=k,raw)
        pred[idx==k]=p[idx==k];ctr[idx==k]=yy[idx!=k].mean(0)
    cfg,_=fit(xx,yy,idx>=0,raw)
    err=lambda z:np.sqrt(((z-yy)**2).mean(0)).tolist()
    report=dict(rows=len(rows),groups=sorted(set(groups)),constant=err(ctr),current=err(raw),forecast=err(pred),blend=err((raw+pred)/2))
    print(report);save(T/'learn/forecast.json',report);save(T/'learn/readout.json',cfg)

