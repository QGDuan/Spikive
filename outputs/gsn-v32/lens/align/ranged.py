"""Resume missing official calibration records with small IPv4 ranges and bounded concurrency."""
from fetch import *
import threading
local=threading.local()
def complete(name):
 tag='tnt'if name in ['Train','Truck']else'mip'
 base=out/name;target=base/'images.bin'
 if target.exists():return
 key=('tandt/'if tag=='tnt'else'')+name.lower()+'/sparse/0/images.bin'
 rec=json.loads((S/(tag+'_index.json')).read_text())[key];off=rec['offset'];end=off+rec['zip_bytes']+384
 def get(seg):
  start,stop=seg
  if not hasattr(local,'session'):local.session=requests.Session()
  for j in range(5):
   if target.exists():return b''
   try:
    with local.session.get(origins[tag],headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'},stream=True,timeout=(10,22))as r:
     assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{stop-1}/')
     b=r.content;assert len(b)==stop-start;return b
   except Exception:
    if j==4:raise
    local.session.close();local.session=requests.Session()
  raise RuntimeError(key)
 step=1048576
 now=time.time();ret=[]
 print('fetch',name,rec['zip_bytes'],flush=True)
 with ThreadPoolExecutor(6)as executor:
  for count,blob in enumerate(executor.map(get,[(start,min(start+step,end))for start in range(off,end,step)]),1):
   ret.append(blob)
   if count%8==0:print(name,count,'MiB',round(time.time()-now,1),flush=True)
 if target.exists():return
 blob=b''.join(ret);n,e=struct.unpack_from('<HH',blob,26);assert blob[:4]==b'PK\x03\x04' and blob[30:30+n].decode()==key
 code=struct.unpack_from('<H',blob,8)[0];start=30+n+e
 q=blob[start:start+rec['zip_bytes']];raw=zlib.decompress(q,-15)if code==8 else q
 assert len(raw)==rec['bytes'] and zlib.crc32(raw)==rec['crc']
 temp=base/'images.ranges';temp.write_bytes(raw);temp.replace(target)
 print(name,'READY',len(raw),round(time.time()-now,1),flush=True)
if __name__=='__main__':
 for s in ['Train','Truck','room','stump','garden','kitchen','bonsai','bicycle']:complete(s)
