"""Learn a quantized synaptic matrix by Hebbian correlation of old, random 3D spike trains.
No camera, name, example coordinate, mask, or GT file is read by this step.
"""
import hashlib,json,numpy as np,torch,time,sys,os
from pathlib import Path
from torch.nn.functional import normalize
Z=Path(__file__).resolve().parents[1]
L=Path(os.getenv('LEARN11','/dev/shm/gsn11/learn'))
D=Path(os.getenv('HEBB11','/dev/shm/gsn11/root/hb'))
D.mkdir(parents=True,exist_ok=True)
def sha(a):return hashlib.sha256(a).hexdigest()
def array(a,dtype=None):return torch.as_tensor(a,dtype=dtype,device='cuda')
@torch.no_grad()
def run(name):
 start=time.monotonic()
 sc,t=name.split('_')
 m=json.loads((Z/'ply'/sc/(t+'.json')).read_text())
 n=m['n'];K=int(os.getenv('K11',1024))
 with np.load(L/(name+'.npz')) as z:
    ptr,seeds,ids=z['row'],z['seeds'],z['ids']
 B=len(seeds);cnt=np.diff(ptr);assert len(ptr)==B+1 and ptr[-1]==len(ids) and ids.min()>=0 and ids.max()<n
 assert len(set(seeds))==len(seeds)
 # Signal at each neuron, one coordinate for each uncontrolled stimulation event.
 F=torch.zeros((n,B),dtype=torch.float16,device='cuda')
 F[array(ids),array(np.repeat(np.arange(B,dtype='i4'),cnt))]=1.
 del ids
 freq=F.sum(1,dtype=torch.float32)
 # Deterministic spherical vector quantization of the activation histories. Index 0 is silent.
 rng=np.random.default_rng(191)
 visible=np.flatnonzero(freq.cpu().numpy()>0)
 idx=array(rng.choice(visible,min(len(visible),32768),replace=False),torch.int64)
 X=F[idx]
 X=normalize(X.float()).half()
 # Sample centres proportional to residual spherical distortion.
 cent=torch.empty((K-1,B),device='cuda',dtype=torch.float16)
 loss=torch.ones(len(idx),device='cuda')
 for j,v in enumerate(rng.random(K-1)):
    c=loss.cumsum(0)
    r=(c<v*c[-1]).sum().clamp_max(len(idx)-1)
    cent[j]=X.index_select(0,r.view(-1))[0]
    d=(X@cent[j].view(-1,1)).view(-1).float()
    loss=torch.minimum(loss,(1-d).clamp_min_(0))
 # Fixed sample, no parameter is selected using downstream evaluation.
 for it in range(7):
    take=(X@cent.T).argmax(1)
    # exact binary sums via GEMM with fp32 accumulation
    A=torch.zeros((K-1,len(idx)),device='cuda',dtype=torch.float16)
    A[take,torch.arange(len(idx),device='cuda')]=1.
    cent=normalize((A@X).float()).half()
    del A
 dst=torch.zeros(n,dtype=torch.int32,device='cuda')
 gram=torch.zeros((K,B),dtype=torch.float32,device='cuda')
 for i in range(0,n,32768):
    x=F[i:i+32768];take=(x@cent.T).argmax(1)+1
    take[freq[i:i+len(x)]==0]=0
    dst[i:i+len(x)]=take
    A=torch.zeros((K,len(x)),device='cuda',dtype=torch.float16)
    A[take,torch.arange(len(x),device='cuda')]=1
    gram+=A@x
    del A
 # Each pattern produces a vector of mean firing rates, not a hard class.
 code=dst.cpu().numpy().astype('<u2')
 count=np.bincount(code,minlength=K)
 gram/=array(np.maximum(count,1),torch.float32)[:,None]
 gram=gram.cpu().numpy()
 assert np.max(gram)<1.01 and np.isfinite(gram).all()
 # Preserve symmetric correlations and conditional strengths for independent ablation.
 S=gram@gram.T
 prob=gram.sum(1)
 norm=np.sqrt(np.maximum(1e-8,S.diagonal().copy()))
 cos=S/(norm[:,None]*norm[None,:])
 cond=S/prob.clip(1e-8)[:,None]
 inv=1/np.maximum(1,cnt)**.5
 W=(gram*inv)@gram.T
 r=np.sqrt(np.maximum(1e-8,W.diagonal().copy()))
 invcos=W/(r[:,None]*r[None,:])
 for h,M in [('co',cos),('cond',cond),('inv',invcos)]:
    mat=np.round(M.clip(0,1)*255).astype('u1');mat[0]=0;mat[:,0]=0
    (D/(name+'.'+h)).write_bytes(mat.tobytes())
 result=dict(name=name,source=sha((L/(name+'.npz')).read_bytes()),n=n,training=B,k=K,coverage=1-count[0]/n,groups=int((count>0).sum()),codeSha=sha(code),featureSha=m['feature_sha'],plySha=m['ply_sha'],cosSha=sha((D/(name+'.co')).read_bytes()),time=time.monotonic()-start,peak=int(torch.cuda.max_memory_allocated()))
 (D/(name+'.json')).write_text(json.dumps(result))
 (D/(name+'.tmp')).write_bytes(code.tobytes())
 (D/(name+'.tmp')).replace(D/(name+'.idx'))
 print(name,B,len(visible),round(result['coverage'],3),result['groups'],round(result['time'],2),result['peak']//2**20,flush=True)
if __name__=='__main__':
 torch.set_num_threads(2)
 torch.cuda.set_per_process_memory_fraction(.37)
 if sys.argv[1:]:
    for k in sys.argv[1:]:run(k)
 else:
    need=[f"{x['scene']}_{x['teacher']}" for x in __import__('csv').DictReader((Z/'ply/index.csv').open())]
    last=time.monotonic()
    while need:
        for k in list(need):
            if (D/(k+'.idx')).exists():need.remove(k);continue
            if (L/(k+'.npz')).exists():
                run(k);need.remove(k);last=time.monotonic()
        if time.monotonic()-last>900:raise RuntimeError(need)
        time.sleep(.5)
