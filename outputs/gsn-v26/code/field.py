"""Surface contacts and scale selection. Input is one frozen field. No prompts, images or other encoder."""
from paths import *
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import scipy.sparse as sp
from scipy.special import expit
from receiver import t
lib=ct.CDLL(str(R/'work/contact.so'))
ptr=ct.c_void_p
lib.contacts.argtypes=[ct.c_int]+[ptr]*5+[ct.c_float]+[ptr]*3
lib.sweep.argtypes=[ptr]*5
lib.contacts.restype=lib.sweep.restype=None
def pp(*a):
 assert all(q.flags.c_contiguous for q in a)
 return [p.ctypes.data for p in a]
def base(s,te):
 tag=f'{s}_{te}';x,raw,z,meta=inputs(s,te)
 f=t.unit(raw);z=z.copy()
 g=np.fromfile(M/f'native/adj/{te}/{s}.adj','<u4').reshape(-1,12)
 y=read(M/f'own/{tag}.json');q=read(M/f'receiver/{tag}.json')
 with np.load(M/f'own/{tag}.npz')as a:c,W=a['codes'],a['F25']
 assert y['xyz']==sha(x) and y['feature']==sha(raw) and q['feature']==sha(raw) and y['adj']==sha(g)
 assert y['codes']==sha(c) and y['F25']==sha(W) and y['observed']==int((c>0).sum())
 return tag,x,f,z,g,c,W,q
def fit(pair):
 start=time.monotonic();s,te=pair;tag,x,f,z,g,c,W,q=base(s,te);n=len(x);K=len(W)
 A=np.zeros((2,K,K),'f4');bridge=np.zeros(n,'<u4');bend=np.zeros(n,'f4')
 h=next(r for r in read(M/'native/pool.json')if r['scene']==s and r['teacher']==te)
 lib.contacts(n,*pp(x,f,z,g,c),max(.01,1-h['T']),*pp(A,bridge,bend))
 live=bridge!=0;j=bridge[live]>>12
 assert (c[live]!=c[j]).all() and c[j].min()>0 and np.isfinite(A).all()
 mass=np.bincount(c,minlength=K).astype('f8');mass[0]=0
 with np.load(M/f'native/links/{tag}.npz')as r:S,L=r['F24']/np.float32(255),r['Wide24']/np.float32(255)
 # Area-normalized shared support. Two different surface groups may have a common third partner.
 b=sp.csr_matrix(L*np.sqrt(mass.astype('f4'))[None,:])
 norm=np.sqrt(b.multiply(b).sum(1).A1)
 P=(b@b.T).toarray()/np.maximum(1e-12,norm[None,:]*norm[:,None])
 P=np.clip(P,0,1);P[P<.5/255]=0;P[0]=0;P[:,0]=0
 proposals=np.ascontiguousarray(np.stack([S,L,P]),'f4')
 labels=np.zeros((2,K,K),'u1');metrics=np.zeros((2,K,4),'f4')
 for fold in range(2):
  lib.sweep(*pp(proposals,mass,A[fold],labels[fold],metrics[fold]))
 assert np.all(labels[:,c[live],c[live]]==1)
 # The scale operator is the mean of the selected continuous proposals on the two graph folds.
 row=np.arange(K);choice=metrics[:,:,0].astype('i4')
 selected=proposals[choice,row].mean(0)
 primary=np.rint(255*selected).clip(0,255).astype('u1')
 primary[0]=0;primary[:,0]=0;np.fill_diagonal(primary[1:,1:],255)
 ids=np.flatnonzero(c>0)
 # Contacts, precomputed at training only. Leave 0 untouched.
 info=dict(scene=s,teacher=te,n=n,valid=len(ids),source=q['feature'],xyz=sha(x),shape=sha(z),graph=sha(g),codes=sha(c),W25=sha(W),
       contacts=sha(bridge),scales=sha(primary),targets=sha(labels),seam_edges=int(live.sum()),bent=int((bend>.5).sum()),
       mean_strength=float((bridge[live]&4095).mean()/4095),cells=np.bincount(choice[:,np.where(mass>0)[0]].ravel(),minlength=3).tolist(),
       sizes=[np.percentile(((w/255)@mass)[c[ids]],[10,50,90,99]).round(1).tolist()for w in [W,primary]],
       stable=float(np.average((labels[0]==labels[1]).all(1),weights=mass)))
 p=M/'surface';p.mkdir(exist_ok=True)
 np.savez_compressed(p/f'{tag}.npz',bridge=bridge,scale=primary,labels=labels,sweep=metrics)
 info['sec']=time.monotonic()-start;write(p/f'{tag}.json',info)
 print(tag,info['seam_edges'],info['bent'],info['cells'],info['sizes'],round(info['sec'],3),flush=True)
 return info
if __name__=='__main__':
 with ProcessPoolExecutor(5)as p:write(R/'metrics/field.json',list(p.map(fit,TAGS)))
