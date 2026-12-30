"""Smallest support representation for orbiting 2DGS. No task labels or saved RGB frames."""
from ray9pack import *
from scipy.special import expit
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
import export8
def axes(sc):
 _,a=export8.restore(sc,'rgb')
 order0=np.load(T/f'{sc}-order.npy')
 n=len(a);sample=np.arange(n)
 rot=Rotation.from_quat(a[:,[58,59,60,57]]).as_matrix()
 major=rot[sample,:,(a[:,55]<a[:,56]).astype(int)];norm=rot[:,:,2].copy()
 norm[norm[:,2]<0]*=-1
 az=np.arctan2(norm[:,1],norm[:,0]);polar=np.arccos(np.clip(norm[:,2],0,1))
 # Hemisphere normal plus turn modulo pi. Re-evaluate long-axis orientation at quantized normal.
 x=np.rint(az*128/np.pi).astype('i4')%256;y=np.rint(polar*126/np.pi).clip(0,63).astype('i4')
 ph=x*np.pi/128;th=y*np.pi/126;cp=np.cos(ph);sp=np.sin(ph);ct=np.cos(th);st=np.sin(th)
 angle=np.arctan2(-major[:,0]*cp*ct-major[:,1]*sp*ct+major[:,2]*st,-major[:,0]*sp+major[:,1]*cp)
 z=np.rint(angle*64/np.pi).astype('i4')%64
 # Relative log minor radius, alpha and polar angles: 6 bits each.
 log_major=a[:,55:57].max(1);ratio=log_major-a[:,55:57].min(1)
 lo,hi=np.percentile(log_major,[.001,99.999]);step=max(float(hi-lo),1.e-8)/255;h=max(float(np.percentile(ratio,99.99)),.1)/63
 size=np.rint((log_major-lo)/step).clip(0,255).astype('u1')
 l=np.rint(ratio/h).clip(0,63).astype('i4')
 alpha=np.rint(63*expit(a[:,54])).clip(1,63).astype('i4')
 e=Enc();e.add('size',size[order0]);e.add('axes',(x+(y<<8)+(z<<14)+(l<<20)+(alpha<<26)).astype('u4')[order0])
 e.add('range',np.asarray([lo,step,h],'f4'))
 total=e.save(n,T/'shared',sc+'-shape')
 return int(total)
def rays(sc):
 # Legacy optional front-ray IDs are XOR-coded against the old top-contributor map.
 d=unpack(sc)
 raw=zlib.decompress((D.parent/'rays'/(sc+'.bin')).read_bytes())
 x=np.frombuffer(raw,'u1').reshape(4,-1).T.copy().view('i4').ravel()
 ids=np.concatenate([d['pick'+str(c['view'])]for c in json.loads((ROOT/'ray/cameras9.json').read_text())[sc]])
 pack=zlib.compress((ids^x).view('u1').reshape(-1,4).T.tobytes(),6)
 dest=T/'rays';dest.mkdir(exist_ok=True,parents=True)
 (dest/(sc+'.bin')).write_bytes(pack)
 return dict(size=len(pack),sha=hashlib.sha256(pack).hexdigest(),delta=True)
def run(sc):
 process(sc);print('shape',sc,axes(sc),flush=True);return rays(sc)
if __name__=='__main__':
 aux()
 with ProcessPoolExecutor(max_workers=3)as pool:
  meta=dict(zip(SCENES,pool.map(run,SCENES)))
 (T/'rays/rays.json').write_text(json.dumps(meta))
