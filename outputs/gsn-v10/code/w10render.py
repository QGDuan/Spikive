"""Compare browser raster PSNR at native resolution, using common JPEG references."""
from w10base import *
import base64,subprocess
from PIL import Image
def run(sc):
 for c in cams[sc]:
  key=f"{sc}_{c['view']}"
  data=(V/f'ray/photos/{key}.js').read_text().split('base64,')[1].split('"')[0]
  b=base64.b64decode(data)
  with Image.open(io.BytesIO(b))as im:
   assert list(im.size)==c['size']
   (T/(key+'.rgb')).write_bytes(im.convert('RGB').tobytes())
 p=subprocess.Popen(['node','code/w10render.cjs',sys.argv[1],sc],stdout=subprocess.PIPE,cwd=V,text=True)
 rows=[]
 for line in p.stdout:
  print(line.strip(),flush=True);rows.append(json.loads(line))
 assert not p.wait()
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=int(os.environ.get('W10_JOBS','2')))as pool:
  out=[q for group in pool.map(run,sys.argv[2:]or SCENES)for q in group]
 write('w10preview_'+sys.argv[1],out)
 for k in sorted(set(q['method']for q in out)):
  x=[q for q in out if q['method']==k];print(k,len(x),*(round(np.mean([q[f]for q in x]),4)for f in ['psnr','ms','pick_agreement']))
