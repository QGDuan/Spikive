"""Read-only manifest walk. No file deletion or relinking."""
from pathlib import Path
from collections import Counter
import json, re, hashlib, os
base=Path(__file__).resolve().parent
root=base.parents[1]/'gsn-v0-1-release/ray'
read=lambda path:(root/path).read_text()
parse=lambda path:json.loads(read(path).splitlines()[0].split('=',1)[1].rstrip(';'))
boot=parse('boot12.js')
extra=parse('boot33.js')
assert set(extra)=={'catalog','groups','packs','examples','surfaces','w14'}
assert len(extra['catalog'])==len(extra['surfaces'])==len(extra['w14'])==20
assert len(boot['catalog'])==8
old=base.parents[1]/'gsn-v33s-release/ray/boot33.js'
old_meta=json.loads(old.read_text().splitlines()[0].split('=',1)[1].rstrip(';'))
assert all(s==old_meta[k] for k,s in extra.items())
files=set(['index.html'])
files.update(re.findall(r'(?:src|href)="([\w.-]+\.(?:js|css))',read('index.html')))
files.update(['dataset29.js','worker29.js','native29.js','local9.js','vendor/ply.js','time12draw.js','decode12.js','integrate32.js','graph18.js','multi29.js'])
files.update(str(r.relative_to(root)) for r in (root/'vendor').glob('*.LICENSE.txt'))
for name in list(files):
 if name.endswith('.js'):
  for ref in re.findall(r"['\"]((?:vendor/)?[a-z0-9_-]+\.js)['\"]",read(name)):
   assert ref in files,(ref,name)
groups={}
def include(group,folder,ms):
 lst=[]
 for m in ms:
  paths=[folder+p for p in m.get('parts',[])]
  if not paths:continue
  assert all((root/q).is_file() for q in paths),(group,paths)
  assert sum((root/q).stat().st_size for q in paths)==m['packed'],(group,paths)
  if os.environ.get('VERIFY_SHA'):
   digest=hashlib.sha256()
   for q in paths:
    with (root/q).open('rb') as fh:
     for buf in iter(lambda:fh.read(1<<20),b''):digest.update(buf)
   assert digest.hexdigest()==m['sha'],(group,paths)
  lst.extend(paths)
 files.update(lst)
 groups[group]=sorted(set(lst))
include('original','data10/',boot['packs'].values())
include('color','color29/',parse('colors29.js').values())
include('vocabulary','',boot['latent'].values())
include('heads','',parse('heads18.js').values())
include('arcs','',parse('graph18.js').values())
include('optical','data33/',extra['surfaces'].values())
include('w14','w14d/',extra['w14'].values())
include('w14_arcs','w14d/',[m['edges'] for m in extra['w14'].values()])
for scene,views in {**boot['catalog'],**extra['catalog']}.items():
 files.update('photos/'+scene+'_'+str(c['view'])+'.js' for c in views)
# Keep in-flight files in joint01. Once all 56 graphs arrive require the packaged manifest to cover every chunk.
joints=parse('joint01.js')
assert set(joints)=={'v0.1','v0.1-m'}
scenes={**boot['catalog'],**extra['catalog']}
shared={}
for version,graphs in joints.items():
 scoped=[]
 for scene,packet in graphs.items():
  assert scene in scenes and packet['scene']==scene and packet['version']==version
  assert packet['mode']=='joint01' and packet['graphSha']==packet['sha']
  assert set(packet['map'])=={'codes','W','temporal','end14','beta01'}
  assert packet['map']['beta01'][2]==96
  assert packet['map']['W'][2]==2048**2
  assert packet['map']['codes'][2]==packet['n']
  fixed=extra['w14'].get(scene)
  if fixed:
   blocks=packet['shared']
   assert packet['packedNet']+blocks['packed']==packet['packed']
   assert packet['n']==fixed['n'] and packet['xyzSha']==fixed['xyzSha']
   assert packet['featureSha']==fixed['featureSha'] and packet['geometrySha']==fixed['geometrySha']
   assert blocks['fields']['xyz']==packet['xyzSha'] and blocks['fields']['f']==packet['featureSha']
   assert shared.setdefault(scene,blocks)==blocks
  else:
   assert 'shared' not in packet and packet['n']==boot['packs'][scene+'-sam2']['n']
  scoped.append({**packet,'packed':packet.get('packedNet',packet['packed'])})
 include(version,'joint01/',scoped)
include('shared','joint01/',shared.values())
paired=set.intersection(*(set(g) for g in joints.values()))
for scene in paired:
 u,m=(g[scene] for g in joints.values())
 assert u['featureSha']==m['featureSha'] and u['xyzSha']==m['xyzSha'] and u['sha']!=m['sha']
pending=56-sum(len(g) for g in joints.values())
if os.environ.get('REQUIRE_COMPLETE'):assert pending==0,pending
actual={str(p.relative_to(root)):p.stat().st_size for p in root.rglob('*') if p.is_file()}
loose=sorted(q for q in actual if q.startswith('joint01/') and q not in files)
files.update(loose)
if os.environ.get('REQUIRE_COMPLETE'):assert not loose,loose
missing=files-set(actual)
assert not missing,sorted(missing)[:5]
other=set(actual)-files
assert all(q.startswith(('w14d/','rgb31/')) or q in ['geometry28.js','names29.js','optics31.js','worker18.js'] for q in other),other
def sizes(names):
 return {'count':len(names),'bytes':sum(actual[q] for q in names),'dir':dict(Counter(q.split('/')[0] if '/' in q else '.' for q in sorted(names)))}
summary={'keep':sizes(files),'unreferenced':sizes(other),'shaChecked':bool(os.environ.get('VERIFY_SHA'))}
summary['groups']={k:sizes(v) for k,v in groups.items()}
summary['joint']={'pending':pending,'paired':len(paired),'extras':loose}
print(json.dumps({**summary,'joint':{'pending':pending,'paired':len(paired),'extras':len(loose)}},ensure_ascii=False))
(base/'assets-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for tag,names in [('required',files),('unreferenced',other),('required-w14d',groups['w14']+groups['w14_arcs'])]:
 (base/('assets-'+tag+'.txt')).write_text(''.join(f'{q}\n' for q in sorted(names)))

