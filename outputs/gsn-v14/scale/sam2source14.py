"""Rebuild the 15 scan97 SAM2 grids. Check raw, native and encoder hashes."""
from pathlib import Path
import os,sys,numpy as np,torch,hashlib,csv
from PIL import Image
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1];RUN=OUT.parent/'work/interactive'
sys.path.insert(0,str(OUT/'gsn-features/code'))
from model7 import load
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.cuda.set_per_process_memory_fraction(2800*2**20/torch.cuda.get_device_properties(0).total_memory)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def unit(x):return F.normalize(x,dim=0)
root=RUN/'rbf/long/recovered/scan97'
folder=Path(os.environ['T'])/'sam2_grids';folder.mkdir(exist_ok=True)
ref={(int(r['view']),r['layer']):r for r in csv.DictReader((OUT/'gsn-v10/metrics/r10_extract_sam2.csv').open(encoding='utf-8-sig'))if r['scene']=='scan97'}
with np.load(OUT/'gsn-v9/models/general9/local/scan97_sam2.npz')as d:
 W=torch.from_numpy(d['W']);mu=torch.from_numpy(d['mean'])
def project(x,ix):return (W[:,ix]@(unit(x).flatten(1)-mu[ix,None])).reshape(32,*x.shape[1:])
def encode(v,m):
 rgb=np.array(Image.open(root/f'images_undistorted/{v:04d}.png').convert('RGB'))
 assert digest(rgb)==ref[v,'native']['source']
 raw=m.extract(rgb)
 data={}
 for key in ('native','encoder'):
    a=raw[key].detach().cpu().float().numpy().astype('<f2')
    assert digest(a)==ref[v,key]['checksum'],(v,key,digest(a),ref[v,key]['checksum'])
    data[key]=torch.from_numpy(a.astype('f4'))
 a=project(data['native'],slice(32))
 z=unit(a+F.interpolate(project(data['encoder'],slice(32,None))[None],size=a.shape[1:],mode='bilinear',align_corners=False)[0]).contiguous().numpy()
 np.savez(folder/f'{v}.npz',z=z,sha=digest(z))
 print('verified',v,digest(z),flush=True)
m=load('sam2','cuda')
assert len(ref)==30
for v in sorted({v for v,_ in ref}):encode(v,m)
print('peak',torch.cuda.max_memory_reserved()/2**20)
