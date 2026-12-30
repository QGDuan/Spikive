"""Check how faithfully each neuron's directional field reproduces training
evidence on a disjoint set of receiver IDs. No test image, example ID or GT."""
from shells import *
def measure(name):
    C=Context(name);n=C.n
    train=np.random.default_rng(97).choice(n,min(n,8192),replace=False)
    others=np.setdiff1d(np.arange(n),train)
    j=np.sort(np.random.default_rng(79).choice(others,min(len(others),8192),replace=False))
    assert not np.intersect1d(train,j).size
    tables=list(index(C,j));J=torch.as_tensor(j,device='cuda')
    x=torch.as_tensor(np.load(OLD/'models'/f'{name}.npz')['xyz'],device='cuda')
    net=np.load(ROOT/'models'/f'{name}_sh.npz')
    r=torch.tensor(net['r'],device='cuda');coeff=torch.tensor(net['L2'],device='cuda',dtype=torch.float32)
    vals=[]
    for s in torch.arange(n,device='cuda').split(768):
        g=teacher(tables,s,J)
        v=x[J][None]-x[s,None]
        d=v.norm(dim=2)/r[s]
        band=(d>.35).int()+(d>.7).int()+(d>1.).int()
        w=coeff[s[:,None],band]
        pred=((sh(unit(v),2)*w).sum(2)>=.5)&(d<=1.5)&(d>0)
        hit=(pred&g).sum(1)
        total=(pred|g).sum(1)
        # Smoothed agreement penalizes fields supported by only one receiver.
        vals.append(torch.stack([hit,total],1).cpu().numpy())
    a,b=np.concatenate(vals,0).T
    trust=np.rint(255*a/(b+2)).astype('u1')
    np.save(ROOT/'models'/f'{name}_trust.npy',trust)
    np.savez_compressed(ROOT/'metrics'/f'{name}_valid.npz',tp=a.astype('u2'),union=b.astype('u2'))
    print(name,np.round(np.percentile(trust/255,[25,50,75,90]),3),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        while not (ROOT/'models'/f'{name}_sh.npz').exists():time.sleep(1)
        measure(name)
