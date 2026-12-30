"""Measure the difference among the four refined fields at fixed Gaussian IDs."""
from w10base import *
import r10_pack as R
def one(sc):
 _,rgb=R.restore(sc,'safe_rgb');out=[]
 for teacher in TEACHERS:
  _,x=R.restore(sc,'safe_'+teacher)
  d=(x-rgb)
  a=np.where(np.any(d[:,:61]!=0,0))[0]
  print(sc,teacher,len(x),float((d[:,:61]!=0).any(1).mean()),a.tolist(),flush=True)
  s=np.exp(rgb[:,55:57].mean(1))
  p=np.divide(np.linalg.norm(d[:,:3],axis=1),s)
  print('pos',np.percentile(p,[25,50,90,99]),'dc',np.percentile(np.max(np.abs(d[:,6:9]),1)*.282*255,[25,50,90,99]),'alpha',np.percentile(np.abs(d[:,54]),[25,50,90,99]),'scale',np.percentile(np.abs(d[:,55:57]),[25,50,90,99]),'quat',np.percentile(np.abs(d[:,57:61]),[25,50,90,99]),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(2)as pool:list(pool.map(one,sys.argv[1:]or SCENES))
