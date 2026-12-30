"""Recover 12-NN solely from XYZ in the aligned RGB cloud. Fit both receiver policies from scratch."""
from paths import *
import zstandard, time12 as gate,fit_terminal14 as end
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(O/'gsn-split/code'))
from export8 import receipt,read_part,unshuffle,STORE
def graph(s):
 rec=receipt(s,'rgb'); n=rec['n']; data=read_part(STORE/s,rec,'rgb.zst')
 xyz=unshuffle(zstandard.ZstdDecompressor().decompress(data,max_output_size=61*n*4),n,61)[:,:3].copy()
 a=cKDTree(xyz).query(xyz,k=13,workers=1)[1].astype('<u4')
 keep=a!=np.arange(n)[:,None];keep[:,-1]=keep[:,:-1].sum(1)<12
 g=a[keep].reshape(n,12)
 assert not (g==np.arange(n)[:,None]).any()
 g.tofile(M/'adj'/f'{s}.adj')
 return dict(scene=s,n=n,source=sha(data),xyz=sha(xyz),adj=sha(g))
def fit(pair):
 s,t=pair
 for m in (gate,end):
  m.ADJ=M/'adj';m.DEST=M/'time12';m.PLY=PLY
 end.target=M/'end14'
 a=gate.run((s,t,65536,True));b=end.train14((s,t))
 return {**a,'terminal_held_bce':b['sphere']}
if __name__=='__main__':
 for path in ('adj','time12','end14'):(M/path).mkdir(exist_ok=True,parents=True)
 with ProcessPoolExecutor(5)as pool:
  write(R/'metrics/graphs.json',list(pool.map(graph,SCENES)))
  print('graph ready',flush=True)
  write(R/'metrics/receivers.json',list(pool.map(fit,TAGS)))
