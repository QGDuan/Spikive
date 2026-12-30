"""Read only the 12 geometric neighbours, ID permutation and seed IDs. No mask loading."""
import os,sys,hashlib,csv,json,zlib,numpy as np
from pathlib import Path
out=Path(os.environ.get('P11_TMP','/dev/shm/gsn11/pulse'))
v=Path(__file__).resolve().parents[2]/'gsn-v10'
data=v/'ray/data10'
M=json.loads((data/'manifest.json').read_text())
def unpack(tag,keys):
 m=M[tag]
 compressed=b''.join((data/p).read_bytes()for p in m['parts'])
 assert hashlib.sha256(compressed).hexdigest()==m['sha']
 x=zlib.decompress(compressed)
 assert len(x)==m['raw']
 for key in keys:
    off,dtype,n,trans=m['map'][key]
    t=np.dtype(dtype)
    if not trans:a=np.frombuffer(x,t,n,off)
    else:a=np.frombuffer(x,'u1',n*t.itemsize,off).reshape(t.itemsize,n).T.copy().view(t).ravel()
    yield a
def adj(sc):
 (order,)=unpack(sc+'-gs',['order'])
 (raw,)=unpack(sc+'-geo',['adj'])
 n=len(order);assert np.array_equal(np.sort(order),np.arange(n))
 a=raw.reshape(n,12).astype('i4')
 g=np.empty((n,12),'i4');ind=np.arange(n)[:,None]+((a>>1)^-(a&1))
 assert ind.max()<n and ind.min()>=0
 g[order]=order[ind]
 return g
if __name__=='__main__':
    keys={}
    for sc in [k[:-3]for k in M if k.endswith('-gs')]:
        g=adj(sc);g.tofile(out/f'{sc}.adj')
        sample=(np.arange(len(g))*2654435761%2**32%len(g))
        for t in ['sam1','sam2','dinov3','radio']:
            k=sc+'_'+t;met=json.loads((v/f'ply/{sc}/{t}.json').read_text())
            assert met['n']==len(g)
            raw=np.memmap(v/'ply'/met['path'],'<f4',mode='r',offset=met['header'],shape=(len(g),110))
            f=raw[:,61:93].copy()
            assert hashlib.sha256(f).hexdigest()==met['feature_sha']
            u=f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1.e-12)
            def quan(j):return np.median(np.sum(u*u[j],1))
            print(k,'null',np.sum(np.linalg.norm(f,axis=1)<1e-5),'nn',quan(g[:,0]),'last',quan(g[:,-1]),'random',quan(sample))
            with np.load(v/f'general10/ids/{k}_Z.npz')as z:seeds=z['seeds'].tolist()
            with (v.parent/'gsn-online/metrics/archive_replay_relief.csv').open(encoding='utf-8-sig')as stream:
                coords=[[int(r[c])for c in ['src','x','y']]for r in csv.DictReader(stream)if r['scene']==sc]
            assert len(coords)==len(seeds)
            keys[k]=dict(sc=sc,seeds=seeds,coords=coords,adj=hashlib.sha256(g).hexdigest(),**met)
    (out/'keys.json').write_text(json.dumps(keys))
