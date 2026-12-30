"""Encode the SAM1 native 32-D readout directly, at the same 17-level budget."""
from vq11 import *
def encode(s):
 k=s+'-sam1';folder=Z/'ply'/s
 m=json.loads((folder/'sam1.json').read_text())
 n=m['n'];g=packs[s+'-gs']
 a=np.memmap(folder/'sam1.ply','<f4',mode='r',offset=m['header'],shape=(n,110))
 f=a[:,61:93].copy();assert sha(f)==m['feature_sha']
 p=unpack(read(g),g,'order');x=f[p];x/=np.maximum(1.e-8,np.linalg.norm(x,axis=1,keepdims=True))
 book,codes,res=quantize(x,levels=17,rounds=8,refine=1)
 live=np.any(x,1)
 r=np.zeros_like(x)
 for i in range(17):r+=book[i,codes[i]]
 mean,p05=checkcos(r,x,live)
 assert not np.any(r[~live])
 pub=Pack();pub.add('books',book);pub.add('codes',codes)
 packed=pub.save(n,temp,k)
 row=dict(tag=k,n=n,nonzero=int(live.sum()),cos17=mean,p05_17=p05,packed=packed)
 print(row,flush=True);return row
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4)as pool:rows=list(pool.map(encode,SCENES))
 with open(Z/'metrics/rvq11_sam1.csv','w')as o:
    w=csv.DictWriter(o,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
