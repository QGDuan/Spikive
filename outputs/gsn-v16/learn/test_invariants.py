"""Tiny assignment-independent tests. No disk assets or GT required."""
from fit import views,projection,K,np,sp

def test():
    z=np.asarray([0,1,1,2,2],np.uint16)
    p=np.asarray([0,3,3,7,6],np.uint16)
    # Two identities with a different arbitrary numbering are equivalent.
    obs=np.stack([z,z,p,p],1)
    h=views(obs)
    _,r,m=projection(z,h)
    A=r[2].toarray()
    assert m[0]==0 and m[1]==m[2]==2
    assert A[1,3]==1 and A[2,6]==A[2,7]==.5
    # A child disagreement splits the parent's single vote with its sibling.
    obs[1,3]=5
    h1=views(obs)
    _,r1,_=projection(z,h1)
    a=r1[2].toarray()
    assert a[1,3]==.75 and a[1,5]==.25
    b=obs.copy()
    b[:,[2,3]]=b[:,[3,2]]
    assert (views(b)[2]!=h1[2]).nnz==0
    # Direction is preserved when projecting source and destination separately.
    w=sp.csr_matrix(([1.],([3],[7])),shape=(K,K))
    y=(r1[2]@w@r1[2].T).toarray()
    assert y[1,2]==.375 and y[2,1]==0.
    print('OK missing, multiplicity, sibling order and directed transfer')
if __name__=='__main__':test()
