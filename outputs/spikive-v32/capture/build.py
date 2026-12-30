"""Generate and verify an isolated same-version export patch. Original C assets are read-only."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess
here=Path(__file__).resolve().parent
base=here.parent/'studioC'
src=base/'ray';dst=here/'ray'
prior=json.loads((base/'proof/manifest.json').read_bytes())
official=json.loads((here.parents[1]/'gsn-v32c-release/release.json').read_bytes())
assert prior['version']==official['version']=='gsn-v32c-release'and prior['sha']==official['sha']
assert prior['count']==1017
def digest(v):return hashlib.sha256(v).hexdigest()
def filehash(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
def write(path,data):
 path.parent.mkdir(exist_ok=True,parents=True)
 if path.exists():
  assert stat.S_ISREG(path.lstat().st_mode)and path.stat().st_nlink==1
  if path.read_bytes()==data:return
 temp=path.with_name(path.name+'.partial')
 with temp.open('xb')as f:f.write(data)
 temp.replace(path)
js,html='play29.js','index.html'
raw=(src/js).read_text()
assert raw.count('function capture12(){')==1
start=raw.index('function capture12(){');stop=raw.index('\n// Local-mode state',start)
capture=raw[start:stop]
a=capture.index(' function text(');z=capture.index(' function tile(',a)
fitting=""" function text(s,x,y,size,c='#eef8fb',width=894){
  // Each title stays inside the same 894 px column as its image. Footer rows span both images.
  const family='px system-ui,"Noto Sans CJK SC",sans-serif';
  let inset;
  for(;;){
   g.font='550 '+size+family;
   const m=g.measureText(s);
   inset=Math.max(0,m.actualBoundingBoxLeft||0);
   const ink=inset+Math.max(m.width,m.actualBoundingBoxRight||0);
   if(ink<=width-2||size<=1)break;
   size=Math.max(1,Math.floor((width-2)*size/ink));
  }
  g.fillStyle=c;g.fillText(s,x+inset,y,width-inset)
 }
"""
capture=capture[:a]+fitting+capture[z:]
assert capture.count(',48,889,33);')==capture.count(',48,953,23,sub);')==1
capture=capture.replace(',48,889,33);',',48,889,33,undefined,1824);').replace(',48,953,23,sub);',',48,953,23,sub,1824);')
new=raw[:start]+capture+raw[stop:];assert new[:start]==raw[:start] and new.endswith(raw[stop:])
oldhtml=(src/html).read_text();oldkey=prior['sha'][js][:16];key=digest(new.encode())[:16]
oldtag='play29.js?v='+oldkey;tag='play29.js?v='+key
assert key!=oldkey and oldhtml.count(oldtag)==1
updated={html:oldhtml.replace(oldtag,tag).encode(),js:new.encode()}
manifest=dict(version=prior['version'],count=0,bytes=0,sha={},webInputsUnchanged=0,optics=0,updated=sorted(updated))
links=0
for name,expected in prior['sha'].items():
 first=src/name;nextfile=dst/name
 assert stat.S_ISREG(first.lstat().st_mode)and first.is_relative_to(src)
 shared=first.suffix=='.bin'or name.startswith('photos/')
 if shared:
  nextfile.parent.mkdir(parents=True,exist_ok=True)
  if not nextfile.exists():os.link(first,nextfile)
  links+=1
 else:
  source=first.read_bytes()
  assert digest(source)==expected,name
  write(nextfile,updated.get(name,source))
 assert not nextfile.is_symlink()and nextfile.samefile(first)==shared
 if not shared:assert nextfile.stat().st_nlink==1
 got=filehash(nextfile)
 if name not in updated:
  assert got==expected,name
  manifest['webInputsUnchanged']+=1
 manifest['count']+=1;manifest['bytes']+=nextfile.stat().st_size
 manifest['sha'][name]=got
 manifest['optics']+=name.startswith('rgb31/')
assert all(not p.is_symlink()for p in dst.rglob('*'))
assert sorted(str(p.relative_to(dst))for p in dst.rglob('*')if p.is_file())==sorted(prior['sha'])
manifest['changed']=sorted(k for k,v in manifest['sha'].items()if v!=prior['sha'][k])
assert manifest['changed']==manifest['updated']==[html,js]
assert manifest.keys()==prior.keys()and manifest['count']==1017 and manifest['webInputsUnchanged']==1015 and manifest['optics']==20
assert (dst/html).read_text().replace(tag,oldtag)==oldhtml
for script in ['play29.js','prompts29.js','plans30.js']:
 assert (dst/html).read_text().count('src="'+script+'?v='+manifest['sha'][script][:16]+'"')==1
 subprocess.run(['node','--check',str(dst/script)],check=True)
assert (dst/js).read_text()==new
assert all(filehash(src/k)==prior['sha'][k] for k in updated)
out=here/'proof/manifest.json'
write(out,(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode())
report=dict(sha=filehash(out),old_key=oldkey,new_key=key,linked=links,only_changed=manifest['changed'],other_assets=manifest['webInputsUnchanged'],total=manifest['count'],bytes=manifest['bytes'])
write(here/'proof/verify.json',(json.dumps(report,indent=2)+'\n').encode())
print('PASS',report)
