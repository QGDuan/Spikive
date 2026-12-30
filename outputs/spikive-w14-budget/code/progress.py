"""Compare the complete optimization target on the held-out receiver fold."""
from receiver import *
import pandas as pd
ROUNDS=('matched',)
def held_inputs(s,ref):
    # Use only time12's original fold zero. Recreate its synthetic events independently.
    path=J/f'tasks/{s}.npz'
    assert h(path)==ref['file']
    with np.load(path) as z:
        k=z['k']==0
        q,a,x,m,y,live,sh,sim,age=[z[key][k] for key in ('q','a','X','M','y','live','strength','sim','lag')]
    assert t.digest(q)==ref['heldSha'] and len(q)==ref['valid']
    k=D/('gsn-v35/fit' if s.startswith('d_') else 'gsn-v34/full14')
    folder=k if s.startswith('d_') else W
    header=read(folder/f'ply/{s}/sam2.json')['header']
    data=np.memmap(folder/f'ply/{s}/sam2.ply',dtype='<f4',mode='r',offset=header,shape=(ref['n'],110))
    adj=np.fromfile(k/f'eval/{s}.adj','<u4').reshape(-1,12)
    assert t.digest(adj)==ref['adj'] and t.digest(data[:,61:93])==ref['input']
    f=t.unit(data[:,61:93].copy())
    block=f[np.column_stack([a,adj[a]])]
    scores=(block*f[a,None,:]).sum(2)
    att=np.exp(scores-scores.max(1,keepdims=True))
    ctx=((block*att[:,:,None]).sum(1)/att.sum(1,keepdims=True)-f[a])
    residual=(ctx*f[q]).sum(1)
    n=len(q)
    valid=live*(sh*sim)
    edges=np.stack([valid,2*sh-1,2*sim-1,age],axis=-1)
    inp=th.tensor(np.column_stack([x[:,1:],residual,np.ones(n),np.zeros((n,4)),edges.reshape(n,-1)]))[None]
    w=ref['calls']['receiver']['x']
    pt=th.from_numpy(init('v0.0',w)[0])[None]
    baseline=voltage(pt,inp)[0].numpy()
    assert np.allclose(t.compute(np.array(w),x,m),baseline,rtol=0,atol=1e-10)
    return inp,th.tensor(y),th.tensor(np.where(y>0,.5/y.mean(),.5/(1-y.mean())))
@th.no_grad()
def check(s):
    sig=read(C.parent/'gsn-v02-budget-release/release.json')['training']
    ref=read(C/f'refs/{s}.json');n=ref['train']
    held,truth,weight=held_inputs(s,ref)
    data=[]
    inp=th.from_numpy(load(s))[None]
    for v in VERSIONS:
        for budget in ROUNDS:
            path=C/f'fit/{budget}/{s}/{v}.json'
            assert h(path)==sig[f'{s}/{budget}/{v}']
            a=read(path);assert ref['trainSha']==a['rows']
            param=th.tensor([a['weights']],dtype=th.float64)
            op=objective(param,inp,n).item()
            if budget=='matched':assert abs(a['loss']-op)<1e-9
            z=voltage(param,inp)[0]
            acc=((z>=0)==(inp[0,:,4]>0)).double().mean().item()
            logits=voltage(param,held)[0]
            bce=(F.softplus((1-2*truth)*logits)*weight).mean().item()
            val=((logits>=0)==(truth>0)).double().mean().item()
            m=param[0]
            data.append(dict(scene=s,mode=v,budget=budget,objective=op,
                             pairAccuracy=acc,heldPairBCE=bce,heldAccuracy=val,bias=m[0].item(),gain=m[3].item(),
                             rho=m[4].item(),edgeNorm=m[5:8].norm().item()))
    return data
if __name__=='__main__':
    th.set_num_threads(1)
    with ProcessPoolExecutor(4) as pool:
        df=pd.DataFrame(sum(pool.map(check,keys()),[]))
    u=pd.read_csv(C/'scenes.csv')
    d=df.merge(u[u.basis=='w14'],on=['scene','mode','budget'],validate='1:1')
    assert len(d)==len(keys())*len(VERSIONS)*len(ROUNDS)
    d.to_csv(C/'checks/objectives.csv',encoding='utf-8-sig',index=False,float_format='%.12g')
    print(len(d),'matched objectives verified')
