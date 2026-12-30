"""Install newly packed assets without removing unrelated user or published files."""
from ray9data import *
import shutil
dest=ROOT/'ray';packs=dest/'data9';packs.mkdir(exist_ok=True)
for folder in (T/'shared',T/'packed'):
 for item in folder.iterdir():
  if item.suffix=='.json':continue
  shutil.copyfile(item,packs/item.name)
 for meta in folder.glob('*.json'):
  manifest=packs/meta.name
  if manifest.exists():
   obsolete=set(json.loads(manifest.read_text())['parts'])-set(json.loads(meta.read_text())['parts'])
   for key in obsolete:
    assert Path(key).name==key and key.endswith('.bin')
    (packs/key).unlink(missing_ok=True)
  shutil.copyfile(meta,manifest)
shutil.copytree(T/'rays',dest/'rays',dirs_exist_ok=True)
shutil.copytree(D.parent/'photos',dest/'photos',dirs_exist_ok=True)
for file in ('examples6.json','base.bin','boundary.bin','joint.bin','surface.bin'):
 shutil.copyfile(D.parent/file,dest/file)
for file in ('stop.bin','selector.bin','cascade.bin'):
 shutil.copyfile(ROOT.parent/'gsn-split/interactive'/file,dest/file)
heads=dest/'heads';heads.mkdir(exist_ok=True)
for t in TEACHERS:
 for sc in {('room_lounge'if sc in ('room','lounge')else sc) for sc in SCENES}:
  for file,suffix in [('stop',''),('reliability','-r')]:
   shutil.copyfile(ROOT/f'models/general9/fixed/{t}/{sc}/{file}.bin',heads/f'{t}-{sc}{suffix}.bin')
print('site bytes',sum(p.stat().st_size for p in dest.rglob('*')if p.is_file()))
