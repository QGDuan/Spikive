"""Compress the incoming pulse histories on the shared 3D surface. No evaluation queries are read."""
from hebb11 import *
import scipy.sparse as sp
extra=L.parent/'extra'
D=Path(os.getenv('ACT11','/dev/shm/gsn11/root/history'))
D.mkdir(parents=True,exist_ok=True)
@torch.no_grad()
def run(sc,t):
 start=time.monotonic()
 name=sc+'_'+t
 m=json.loads((Z/'ply'/sc/(t+'.json')).read_text())
 n=m['n'];K=int(os.getenv('K11',2048))
 ctr=[];ss=[]
 for p in (L,extra):
    with np.load(p/(name+'.npz')) as z:
        ptr,seeds,ids=z['row'],z['seeds'],z['ids']
        B=len(seeds);assert len(ptr)==B+1 and ptr[0]==0 and ptr[-1]==len(ids)
        if B==0:continue
        assert len(ids)>0 and ids.min()>=0 and ids.max()<n and (np.diff(ptr)>0).all()
        ctr.append(sp.csr_matrix((np.ones(len(ids),'f4'),ids,ptr),shape=(B,n)))
        ss.append(seeds)
 seeds=np.concatenate(ss)
 assert len(set(seeds))==len(seeds)
 F=sp.vstack(ctr,format='csr')
 del ctr
 sizes=np.diff(F.indptr); B=len(sizes)
 assert B==8192
 # Random projection of the spike trains for fast, area-normalized angular clustering.
 rng=np.random.default_rng(191)
 visible=np.asarray(F.getnnz(axis=0)>0)
 idx=array(rng.choice(np.flatnonzero(visible),min(49152,visible.sum()),replace=False),torch.int64)
 proj=rng.standard_normal((B,192),dtype='f4')
 P=proj/(sizes[:,None].astype('f4')**float(os.getenv('EXP11','0.75')))
 A=F.T.tocsr()
 spg=torch.sparse_csr_tensor(array(A.indptr),array(A.indices),array(A.data),size=A.shape,device='cuda')
 G=normalize(spg@array(P)).half()
 del A,spg
 X=G[idx]
 cent=torch.empty((K-1,X.shape[1]),device='cuda',dtype=torch.float16)
 loss=torch.ones(len(idx),device='cuda')
 for j,v in enumerate(rng.random(K-1)):
    c=loss.cumsum(0)
    r=(c<v*c[-1]).sum().clamp_max(len(idx)-1)
    cent[j]=X.index_select(0,r.view(-1))[0]
    sim=(X@cent[j].view(-1,1)).view(-1).float()
    loss=torch.minimum(loss,(1-sim).clamp_min_(0))
 for it in range(9):
    take=(X@cent.T).argmax(1)
    A=torch.zeros((K-1,len(idx)),device='cuda',dtype=torch.float16)
    A[take,torch.arange(len(idx),device='cuda')]=1.
    cent=normalize((A@X).float()).half()
    del A
 code=torch.cat([(g@cent.T).argmax(1)+1 for g in G.split(24576)]).cpu().numpy().astype('<u2')
 code[~visible]=0
 count=np.bincount(code,minlength=K)
 # Ratio of neurons in each response channel activated by an impulse.
 a,b=Ashape=F.shape
 gram=np.zeros((a,K),'f4')
 for j,(l,r) in enumerate(zip(F.indptr,F.indptr[1:])):
    gram[j]=np.bincount(code[F.indices[l:r]],minlength=K)
 gram/=count.clip(1)[None];gram[:,0]=0
 assert gram.max()<=1.0001
 C=sp.csr_matrix(gram)
 def tab(M,tag):
    W=np.rint(M.clip(0,1)*255).astype('u1');W[0]=0;W[:,0]=0
    (D/(name+'.'+tag)).write_bytes(W.tobytes())
 E=sp.csr_matrix((np.ones(B,'f4'),(code[seeds],np.arange(B))),shape=(K,B))
 prob=(E@C).toarray()/np.maximum(E.sum(1).A,1)
 a=E.sum(1).A[:,0]
 H=C.multiply((1/sizes.clip(1))[:,None]).tocsr()
 G=(H.T@H).toarray()
 norm=np.sqrt(G.diagonal()).clip(1.e-12)
 inv=G/(norm[:,None]*norm[None,:])
 tab(inv,'inv');tab(prob,'cond')
 tab((prob*a[:,None]+inv)/(a+1)[:,None],'bayes')
 q=H.T.tocsr();r=(q@H).toarray()
 tab(r/(r.diagonal()[:,None].clip(1e-20)),'dir')
 T=gram.astype('f4')
 (D/(name+'.rates')).write_bytes(np.rint(T*255).astype('u1').tobytes())
 (D/(name+'.seeds')).write_bytes(seeds.astype('<i4').tobytes())
 (D/(name+'.idx')).write_bytes(code.tobytes())
 result=dict(name=name,source=[sha((p/(name+'.npz')).read_bytes())for p in (L,extra)],n=n,training=B,k=K,coverage=1-count[0]/n,groups=int((count>0).sum()),codeSha=sha(code),time=time.monotonic()-start,peak=int(torch.cuda.max_memory_allocated()))
 (D/(name+'.json')).write_text(json.dumps(result));print(name,n,result['coverage'],round(result['time'],2),result['peak']//2**20,flush=True)
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.20)
 for t in sys.argv[1:]or['sam1']:
    for sc in ['scan97','horse','garden','room','truck','lounge','bonsai','scan24']:run(sc,t)
