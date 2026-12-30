"""Dynamic query readout. Five-fold evaluation leaves out every alias of the inferred physical source."""
from m33base import *
from score33 import Score,Auto,inputs,split,STEPS,t,np,gains,read
class Quality(Auto):
 @t.inference_mode()
 def rate(self,q,p,digital=True):
    a,b=[((t.as_tensor(x).float()-m)/s).clip(-3.,3.)for x,m,s in zip((q,p),self.mean,self.sd)]
    return self.net(a,b,digital).numpy()
def group(s):
 families=sorted(set(map(split,SC)))
 assert len(families)==19
 return families.index(split(s))%5
def train(X,Y,keep):
 t.manual_seed(33051)
 net=Score()
 opt=t.optim.AdamW(net.parameters(),lr=.005,weight_decay=.04)
 av=[a[keep].mean(0 if a.ndim==2 else (0,1))for a in X]
 sd=[a[keep].std(0 if a.ndim==2 else (0,1)).clip(1.e-6)for a in X]
 q,p=[t.Tensor(((a[keep]-m)/v).clip(-3.,3.))for a,m,v in zip(X,av,sd)]
 y=t.Tensor(Y[keep])
 for i in range(64):
    opt.zero_grad()
    loss=(net(q,p,i>=40)-y).square().mean()
    loss.backward();opt.step()
 return dict(state={k:v.detach().cpu().tolist()for k,v in net.state_dict().items()},location=[v.tolist()for v in av],spread=[v.tolist()for v in sd],steps=STEPS)
def fitmode(mode):
 rows=[(s,r)for s in SC for r in read(M/f'quality/rows/{s}.json')if r['mode']==mode]
 assert len(rows)==896
 X=[np.asarray([r[k]for s,r in rows],dtype='f4')for k in ('q','p')]
 Y=np.asarray([r['y']for s,r in rows]);Z=Y-Y.mean(1,keepdims=True)
 auto=np.asarray([r['auto']for s,r in rows])
 folds=np.asarray([group(s) for s,r in rows])
 a=np.zeros_like(Y);b=np.zeros_like(Y)
 for f in range(5):
    ix=folds!=f
    model=train(X,Z,ix)
    train_groups=sorted({split(s)for i,(s,r)in enumerate(rows)if ix[i]})
    assert not set(train_groups).intersection({split(s)for i,(s,r)in enumerate(rows)if not ix[i]})
    model['included']=train_groups
    dump(M/f'quality/{mode}/{f}.json',model)
    net=Quality(model)
    a[~ix]=net.rate(X[0][~ix],X[1][~ix])
    b[~ix]=net.rate(X[0][~ix],X[1][~ix],False)
 def score(k):
    return dict(IoU=float(Y[np.arange(len(rows)),k].mean()),counts=np.bincount(k,minlength=3).tolist())
 report=dict(n=len(rows),automatic=score(auto),spike=score(a.argmax(1)),analog=score(b.argmax(1)),oracle=score(Y.argmax(1)),equal=float((a.argmax(1)==b.argmax(1)).mean()))
 dump(M/f'quality/{mode}/validation.json',report)
 print(mode,report,flush=True)
if __name__=='__main__':
 sys.addaudithook(guard_train)
 t.set_num_threads(1)
 for mode in ('V33','V33M'):fitmode(mode)
