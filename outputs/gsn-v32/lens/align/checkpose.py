"""Read secondary official camera listings only. Do not read scene depth bounds."""
from fetch import *
import numpy as np,io
def loadindex(s):
 tag='mip';member=s+'/poses_bounds.npy';rec=json.loads((S/(tag+'_index.json')).read_text())[member]
 a=rec['offset'];b=a+rec['zip_bytes']+500
 for attempt in range(4):
  try:
   with requests.get(origins[tag],headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},timeout=(10,18),stream=True)as resp:
    assert resp.status_code==206 and resp.headers['Content-Range'].startswith(f'bytes {a}-{b-1}/')
    blob=resp.content;assert len(blob)==b-a
    break
  except Exception:
   if attempt==3:raise
   time.sleep(1+attempt)
 n,e=struct.unpack_from('<HH',blob,26);assert blob[30:30+n].decode()==member
 code=struct.unpack_from('<H',blob,8)[0];start=30+n+e
 raw=blob[start:start+rec['zip_bytes']];raw=zlib.decompress(raw,-15) if code==8 else raw
 assert len(raw)==rec['bytes'] and zlib.crc32(raw)==rec['crc']
 mat=np.load(io.BytesIO(raw),allow_pickle=False)[:,:15].reshape(-1,3,5)
 print(s,mat.shape,mat[0,:,4],flush=True)
 # Save only the pose columns and intrinsics, excluding both per-frame bounds.
 np.save(P/(s+'_poses.npy'),mat)
if __name__=='__main__':
 with ThreadPoolExecutor(3)as pool:list(pool.map(loadindex,five[:6]))
