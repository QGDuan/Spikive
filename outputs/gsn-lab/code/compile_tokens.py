"""Build seed-independent sparse view token tables. Only uniform grid SAM masks.
One mask token per winning grid prompt. Pixel codes combine a winning token
and membership bits across all tokens. No test images, prompts or labels read.
"""
from generate import *
import zlib,struct,hashlib
DATA=LAB/'tokens'
@torch.no_grad()
def table(a,p,c):
    m=a['masks'][:,0];Q=a['quality'][:,0]
    h,w=m.shape[1],256
    y=np.clip(p[:,1].astype('f4')*h/a['dims'][0],0,h-1).astype(int)
    x=np.clip(p[:,0].astype('f4')*w/a['dims'][1],0,w-1).astype(int)
    valid=np.rint(c*255).clip(0,255).astype('u1')
    gy,gx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    xy=torch.stack((gx,gy),dim=-1).reshape(-1,2)
    where=torch.as_tensor(a['pts']/4,device='cuda')
    mt=torch.as_tensor(np.unpackbits(m,axis=-1).reshape(len(Q),-1),device='cuda')
    qt=torch.as_tensor(Q,device='cuda')
    bad=(mt.sum(1)>=.75*h*w)
    winners=[]
    for k,t in enumerate(xy.split(8192)):
        scores=qt[:,None]-(where[:,None]-t[None]).square().sum(2).sqrt()/30
        hit=mt[:,8192*k:8192*k+len(t)].bool()&~bad[:,None]
        best=scores.masked_fill_(~hit,-1e6).argmax(0)
        winners.append(torch.where(hit.any(0),best,-1).cpu().numpy())
    best=np.concatenate(winners)
    ids=np.unique(best[best>=0])
    qual=np.r_[0,np.rint(380*np.maximum(Q[ids]-.40,0))].clip(0,255).astype('u1')
    remap=np.where(best<0,0,1+np.searchsorted(ids,best)).astype('<u2')
    bits=np.packbits(mt[ids].cpu().numpy(),axis=0).T.copy()
    # Deduplicate aligned binary signatures including the nearest/quality winner.
    bs=np.column_stack((remap.view('u1').reshape(-1,2),bits))
    dic,inverse=np.unique(bs.view(('V',bs.shape[1])).ravel(),return_inverse=True)
    assert len(dic)<65536
    lookup=inverse.reshape(h,w)[y,x].astype('<u2');lookup[valid==0]=0
    return struct.pack('<III',len(dic),len(qual),bits.shape[1])+qual.tobytes()+dic.tobytes()+lookup.tobytes()+valid.tobytes()
def create(base):
    DATA.mkdir(exist_ok=True)
    manifest={}
    for k in list(PAIRS)+['scan24','scan97']:
        r=base/'scenes'/k;obs=observations(r);n=obs['conf'].shape[1]
        start=time.time()
        blob=struct.pack('<II',n,len(obs['views']))
        for j,v in enumerate(obs['views']):
            a=dict(np.load(base/'lab'/k/f'grid{v}.npz'))
            blob+=table(a,obs['locations'][j],obs['conf'][j])
        enc=zlib.compress(blob,6)
        (DATA/f'{k}.bin').write_bytes(enc)
        manifest[k]=dict(n=n,views=obs['views'].astype(int).tolist(),bytes=len(enc),raw=len(blob),sha=hashlib.sha256(enc).hexdigest())
        print(k,len(blob),len(enc),round(time.time()-start,2),flush=True)
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':create(Path(sys.argv[1]))
