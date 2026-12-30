"""Training-view dictionary, read without the teacher or unprojecting the test masks."""
from pathlib import Path
import numpy as np, zlib,struct
DATA=Path(__file__).resolve().parents[1]/'tokens'
class Context:
    def __init__(self,scene):
        b=zlib.decompress((DATA/f'{scene}.bin').read_bytes())
        self.n,v=struct.unpack_from('<II',b);self.tables=[];start=8
        for _ in range(v):
            r,k,w=struct.unpack_from('<III',b,start);start+=12
            q=np.frombuffer(b,'u1',k,start);start+=k
            chunk=np.frombuffer(b,'u1',r*(w+2),start).reshape(r,w+2);start+=chunk.size
            code=chunk[:,:2].copy().view('<u2').ravel()
            loc=np.frombuffer(b,'<u2',self.n,start);start+=2*self.n
            c=np.frombuffer(b,'u1',self.n,start);start+=self.n
            self.tables.append((q,code,chunk[:,2:],loc,c))
        assert start==len(b)
    def votes(self,s):
        yes=np.zeros(self.n,'i4');total=yes.copy();count=0
        for q,code,bits,loc,c in self.tables:
            if not c[s]:continue
            k=int(code[loc[s]])
            if not q[k]:continue
            v=np.minimum(c[s],c).astype('i4')*int(q[k])
            count+=int(v[s]>=13770)
            y=(bits[:,(k-1)//8]>>(7-(k-1)%8))&1
            total+=v;yes+=v*y[loc]
        return yes,total,count
    def predict(self,s):
        a,w,k=self.votes(s)
        # scale of evidence 255*200
        g=(a>=13770)&(100*a>=53*w)
        if s>=0:g[s]=True
        else:g[:]=False
        return g,a,w,k

from evaluate_gate import decision
def choose(local,g,a,w,k):
    c=int(g[local].sum());ng=int(g.sum());l=len(local)
    mean=float((a[g]/np.maximum(w[g],1)).mean()) if ng else 0.
    tag=decision(l,ng,c,k,mean)
    # Explicit uncertainty veto for a large change relative to the local core.
    if tag!='local' and (ng>3*l and 16*ng>len(g) or l==1 and mean<.75):tag='guard'
    s=np.flatnonzero(g).astype('i4') if tag not in ('local','guard') else local
    return s,dict(gate=tag,local=l,global_n=ng,inside=c,mean=mean,views=k)
