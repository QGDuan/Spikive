"""Compress an RGB-only 2DGS into oriented surfels with degree-3 SH and calibrated hit maps."""
from w10base import *
from w10vq import quantize
from scipy.special import expit
from scipy.spatial.transform import Rotation
import tempfile
def primitive(a):
 rot=Rotation.from_quat(a[:,[58,59,60,57]]).as_matrix()
 tang=rot[:,:,:2]*np.exp(a[:,55:57].astype('f8'))[:,None,:]
 return rot,tang,expit(a[:,54].astype('f8'))
def geometric_fields(e,a,rot,alpha,perm,base=None):
 n=len(a);j=np.arange(n)
 major=rot[j,:,(a[:,55]<a[:,56]).astype(int)]
 norm=rot[:,:,2].copy();norm[norm[:,2]<0]*=-1
 az=np.arctan2(norm[:,1],norm[:,0]);polar=np.arccos(np.clip(norm[:,2],0,1))
 x=np.rint(az*128/np.pi).astype('i4')%256;y=np.rint(polar*510/np.pi).clip(0,255).astype('i4')
 ph=x*np.pi/128;th=y*np.pi/510;cp=np.cos(ph);sp=np.sin(ph);ct=np.cos(th);st=np.sin(th)
 angle=np.arctan2(-major[:,0]*cp*ct-major[:,1]*sp*ct+major[:,2]*st,-major[:,0]*sp+major[:,1]*cp)
 z=np.rint(angle*256/np.pi).astype('i4')%256
 log_major=a[:,55:57].max(1);ratio=log_major-a[:,55:57].min(1)
 lo,hi=np.percentile(log_major,[.001,99.999]);step=max(float(hi-lo),1.e-8)/255;h=max(float(np.percentile(ratio,99.99)),.1)/255
 if base is not None:lo,step,h=base['range']
 size=np.rint((log_major-lo)/step).clip(0,255).astype('u1')
 l=np.rint(ratio/h).clip(0,255).astype('u1')
 v=np.rint(255*alpha).astype('u1')
 e.add('shape',np.asarray([size,l,v,x,y,z],dtype='u1')[:,perm]);e.add('range',np.asarray([lo,step,h],'f4'))
 xyz=a[perm,:3];corners=np.arange(0,n,128);low=np.minimum.reduceat(xyz,corners)
 step=np.maximum(np.maximum.reduceat(xyz,corners)-low,1.e-12)/65535
 if base is not None:low,step=base['xyz0'].reshape(-1,3),base['xyz1'].reshape(-1,3)
 q=np.rint((xyz-low.repeat(128,axis=0)[:n])/step.repeat(128,axis=0)[:n]).clip(0,65535).astype('u2')
 e.add('xyz0',low);e.add('xyz1',step);e.add('xyz',q)
def process(sc,src,levels,full):
 import dtu_scene
 a=load(sc,src);n=len(a);perm=order(sc);e=Pack()
 e.add('order',perm)
 rot,tang,alpha=primitive(a)
 geometric_fields(e,a,rot,alpha,perm)
 dc=.5+.28209479177387814*a[:,6:9]
 lo,hi=np.percentile(dc,[.005,99.995])
 low=min(float(lo),0);step=(max(float(hi),1)-low)/255
 e.add('dcrange',np.array([low,step],'f4'))
 e.add('dc',np.rint((dc[perm]-low)/step).clip(0,255).astype('u1').T)
 # RGB directions are kept in PLY's channel-major coefficient order.
 sh=np.ascontiguousarray(a[:,9:54].astype('f4'))
 books,codes,res=quantize(sh,levels=levels,train=16000,rounds=7,refine=1)
 e.add('shbooks',books);e.add('shcodes',codes[:,perm])
 store=T/src
 size=e.save(n,store,sc+'-gs')
 del e
 if full:
  for key,data in [('xyz',a[:,:3]),('tangent',tang.transpose(0,2,1)),('dc',dc),('books',sh),('alpha',alpha)]:
   np.ascontiguousarray(data,dtype='<f4').tofile(store/f'{sc}-full-{key}')
 with tempfile.TemporaryDirectory()as tmp:func=dtu_scene.build(Path(tmp))
 geo=np.ascontiguousarray(a[:,:3]),tang,alpha
 p=Pack()
 for c in cams[sc]:
  view=(c['view'],*c['size'],np.array(c['K']),np.array(c['R']).reshape(3,3),np.array(c['T']))
  ids=dtu_scene.render(func,geo,view,1,False)[0]
  p.add('pick'+str(c['view']),ids)
 b=p.save(n,store,sc+'-rays')
 row=dict(scene=sc,src=src,n=n,levels=levels,geometry=sha(a[:,:61]),rgb_bytes=size,pick_bytes=b,sh_residual=float(np.mean(res**2)**.5))
 print(row,flush=True);return row
def job(args):return process(*args)
if __name__=='__main__':
 src=sys.argv[1];scenes=sys.argv[2:]or SCENES
 with ProcessPoolExecutor(max_workers=int(os.environ.get('W10_JOBS','2')))as pool:
  rows=list(pool.map(job,[(sc,src,int(os.environ.get('W10_SH','5')),os.environ.get('W10_RAW','1')=='1')for sc in scenes]))
 write('w10display_'+src,rows)
 print('total',sum(r['rgb_bytes']+r['pick_bytes']for r in rows))
