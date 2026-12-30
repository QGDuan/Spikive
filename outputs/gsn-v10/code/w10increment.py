"""Run independent camera QA as source PLYs arrive, then collect 72 native-size renders."""
from w10base import *
import subprocess,base64
from PIL import Image
def ready(sc):
 return all((T/'delta'/f'{sc}-{t}.proof.json').is_file()for t in TEACHERS)
def run(sc):
 for c in cams[sc]:
  key=f"{sc}_{c['view']}"
  x=(V/f'ray/photos/{key}.js').read_text().split('base64,')[1].split('"')[0]
  with Image.open(io.BytesIO(base64.b64decode(x)))as im:
   assert list(im.size)==c['size']
   (T/(key+'.rgb')).write_bytes(im.convert('RGB').tobytes())
 rows=[json.loads(line)for line in subprocess.check_output(['node','code/w10render.cjs','independent',sc],cwd=V,text=True).splitlines()]
 print(sc,len(rows),np.mean([x['psnr']for x in rows]),flush=True);return rows
if __name__=='__main__':
 out=[];done=set()
 while len(done)<8:
  ready_list=[sc for sc in SCENES if sc not in done and ready(sc)]
  if not ready_list:time.sleep(3)
  for sc in ready_list:out+=run(sc);done.add(sc)
 assert len(out)==72
 write('w10preview_independent',out)
 for teacher in TEACHERS:
  assert len([r for r in out if r['method']==teacher])==18
  print(teacher,[float(np.mean([x[key]for x in out if x['method']==teacher]))for key in ['psnr','pick_agreement','ms']])
