"""Compare the actual unbiased-neighbour and deterministic contrast distribution for each SAM1 field."""
from a11_lineage import *
from p11prep import adj
out=[]
for sc in E.SCENES:
 g=adj(sc)
 n=len(g)
 i=np.arange(n,dtype='i8')
 h=(i*2654435761)%(2**32)
 for label,stem,fn in [('V5','F5',raw),('V8','F8',global8),('V10','',local)]:
  x=fn(sc)
  # Reproduce the JS sequential 64-bit L2 normalization; keep the float32 field on disk unchanged.
  n2=np.zeros(n,'f8')
  for vi in x.T:n2+=vi.astype('f8')**2
  valid=n2>0
  f=(x/np.maximum(1e-24,np.sqrt(n2[:,None]))).astype('f4')
  ref=next(q for q in read(dst/f'p11_{stem}adaptive_proof.csv')if q['sc']==sc and q['teacher']=='sam1')
  assert E.sha(f)==ref['sha'] and E.sha(g)==ref['adjSha']
  t=float(ref['threshold'])
  row=dict(scene=sc,method=label,threshold=t,valid=valid.sum(),total=n)
  for key,j in [('adjacent',g[i,h%12]),('contrast',h%n)]:
   ok=valid&valid[j]&(j!=i)
   sim=np.zeros(n,'f8')
   for c in range(32):
    v=f[:,c].astype('f8')
    sim+=v*v[j]
   s=sim[ok]
   row.update({key+'_'+q:v for q,v in dict(n=len(s),mean=s.mean(),median=np.median(s),pass85=np.mean(s>=.85),adapt=np.mean(s>=t),clone=np.mean(s>1.-1.e-6)).items()})
  out.append(row)
  print(sc,label,t,round(row['adjacent_pass85'],3),round(row['contrast_pass85'],3),flush=True)
write(dst/'a11_angles.csv',out)
