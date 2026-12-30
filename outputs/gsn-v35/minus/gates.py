"""Train only on xyz, 12-NN and native frozen 32D, using the original W14 receiver code."""
from common import *
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(H/'code'))
import time12 as gate,fit_terminal14 as end
def learn(s):
 for m in gate,end:
  m.PLY=H/'ply';m.ADJ=R/'adj';m.DEST=P/'time12'
 end.target=P/'end14'
 x,f=raw(s);n=len(x);g=cKDTree(x).query(x,k=13,workers=1)[1].astype('<u4')
 keep=g!=np.arange(n)[:,None];keep[:,-1]=keep[:,:-1].sum(1)<12
 adj=g[keep].reshape(n,12)
 assert (adj!=np.arange(n)[:,None]).all()
 adj.tofile(R/f'adj/{s}.adj')
 print('adj',s,n,flush=True)
 a=gate.run((s,'sam2',min(sum(np.einsum('ij,ij->i',f,f)>.5),65536),True))
 b=end.train14((s,'sam2'));return dict(scene=s,feature=sha(f),geometry=sha(x),adj=sha(adj),received=a['valid'],end_bce=b['sphere'])
if __name__=='__main__':
 for d in ['time12','end14']:(P/d).mkdir(exist_ok=True)
 with ProcessPoolExecutor(4)as pool:
  result=list(pool.map(learn,SCENES))
 save(P/'gates.json',dict(code={p:sha_file(H/'code'/p)for p in ['time12.py','fit_terminal14.py']},scenes=result))
