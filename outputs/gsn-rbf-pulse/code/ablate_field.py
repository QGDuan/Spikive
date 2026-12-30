"""Counterfactuals under the final unconditioned circuit; same input evidence matrices."""
from profiles import *
from rbf_engine import Packed
def deploy(sc):
    m=OUT/'models'
    z=Profiles(sc);w=z.local_w()
    gate=z.links(.70,.75)
    orig=np.where(gate,.54,w)
    # Baseline by construction identical to selected pure fast graph
    tmp=CACHE/f'{sc}_verified.bin'
    pack(tmp,z.n,z.src,z.dst,orig,exact=True)
    assert tmp.read_bytes()==(m/f'{sc}_rbf.bin').read_bytes()
    z.write('single',np.where(orig>=1,1.,0.))
    # Constants as controls: same remote candidate generators and pair evidence, angular fit removed.
    hold=np.load(OUT/'metrics'/f'{sc}_holdout.npy').astype('f4')
    tau=hold[:,4]/(hold[:,5]+2)
    g=(z.local<0)&(z.strong>=.90)&(z.pos>=2)&(np.minimum(z.f,z.fr)>=.70)&(np.minimum(tau[z.src],tau[z.dst])>=.75)
    z.write('iso',np.where(g,.54,z.local_w('radial')))
    # Fix topology candidates and reliability at original values; rotate only angular query by 90 degrees about z.
    x=torch.tensor(np.load(OLD/'models'/f'{sc}.npz')['xyz'],device='cuda')
    field=np.load(m/f'{sc}_field.npz')
    c=torch.as_tensor(field['c'],device='cuda',dtype=torch.float32)
    r=torch.as_tensor(field['r'].ravel(),device='cuda')
    def rotate(src,dst):
        src=torch.tensor(src,device='cuda');dst=torch.tensor(dst,device='cuda')
        buf=[]
        for i,j in zip(src.split(262144),dst.split(262144)):
            v=x[j]-x[i];u=v.norm(dim=-1)/r[i]
            rot=torch.stack([-v[:,1],v[:,0],v[:,2]],-1)
            Y=sh(unit(rot),2)
            a=(((Y[:,None,:]*c[i]).sum(-1)*kernel(u)).sum(1)*envelope(u)).clamp(0,1)
            buf.append(a.cpu().numpy())
        return np.concatenate(buf)
    z.h,z.hr=rotate(z.src,z.dst),rotate(z.dst,z.src)
    z.write('turned',np.where(z.links(.70,.75),.54,z.local_w()))
    # Control with identical contact degree in each row: permute the current labels
    # within radial bands of each sender, no added edges or deleted edges.
    use=orig>0;node=z.src[use];v=orig[use]
    groups=8*node+np.minimum((z.d[use]*4).astype('i4'),7)
    ix=np.argsort(groups,kind='stable')
    jx=np.lexsort((np.random.default_rng(8807).random(len(v)),groups))
    tmp=v.copy();tmp[ix]=v[jx]
    shuffled=orig.copy();shuffled[use]=tmp
    z.write('shuffled',shuffled)
    print(sc,len(v),int((tmp!=v).sum()),'remote',int(gate.sum()),flush=True)
if __name__=='__main__':
    for sc in SCENES:deploy(sc)
