"""Immutable production snapshot, verified rollback. Never rewrite the W14 archive or its linked assets."""
from baseline import *
import shutil
L=O.parent/'local-gsn';stage=T/'studioC/ray';R=O/'gsn-v32b-release';release=O/'gsn-v32c-release';site=release/'ray'
base=L/'current';server=L/'serve.cjs';label=release.name;manifest=T/'studioC/proof/manifest.json'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  while data:=f.read(2**20):h.update(data)
 return h.hexdigest()
def files(folder):
 items=sorted(folder.rglob('*'))
 assert all(not a.is_symlink() and not a.name.startswith('.')for a in items)
 return {str(a.relative_to(folder)):digest(a)for a in items if a.is_file()}
def protect(hashes):
 old=js(R/'release.json')['sha']
 assert hashes.keys()==old.keys()
 changed=sorted(k for k,h in old.items()if hashes[k]!=h)
 assert changed and set(changed)<=set(['index.html','plans30.js','play29.js','prompts29.js']),changed
 proof=js(manifest)
 assert proof['version']==label and hashes==proof['sha']
 assert hashes['worker29.js']==digest(Q/'ray/worker29.js')
 assert len(js(T/'judge/seeds.json'))==len(list((T/'runtime').glob('*.json')))==28
 for s in js(T/'judge/seeds.json'):
    assert js(T/f'runtime/{s}.json')['source']==js(V/f'free/data/{s}.json')['source']
    assert digest(T/f'runtimeC/{s}.json')==js(T/'lockC.json')['runtime'][s]
    assert digest(T/f'runtimeB/{s}.json')==js(T/'lockB.json')['runtime'][s]
    assert digest(T/f'runtime/{s}.json')==js(T/'lock.json')['runtime'][s]
def other():
 v=O/'spikive-v31'
 paths=[T/f'code/{k}'for k in ['neuron.py','v32c.cjs','serviceC.py','compass.py','dendrite.py','event32.so','repeat.so','service.py','ray.worker.cjs']]+[v/'raypick/layers.node',v/'raypick/receptor.cjs',v/'code/v31c.cjs',L/'v30.cjs']
 paths+=[T/'lockC.json']+sorted((T/'runtimeC').glob('*.json'))
 paths+=sorted((T/'runtimeB').glob('*.json'))+[T/'lockB.json',T/'lock.json',T/'metrics/support.txt']+sorted((T/'runtime').glob('*.json'))+sorted((v/'free/code').glob('*.py'))
 paths+=sorted((v/'raypick').glob('*.u8'))+sorted((V/'free/code').glob('*.py'))
 return {str(p.relative_to(O.parent)):digest(p)for p in paths}
def snapshot():
 assert base.resolve()==R/'ray' and digest(T/'code/serve.B.cjs')==digest(server)
 assert files(R/'ray')==js(R/'release.json')['sha']
 h=files(stage);protect(h)
 size=sum((stage/k).stat().st_size for k in h)
 conf=dict(version=label,sha=h,files=len(h),bytes=size,previous=R.name,default='scan97/sam2/w14',extension='V30Stable',free='V32C',previous_free='V32B',api=other(),server=digest(T/'code/serve.C.cjs'))
 if not site.exists():
    tmp=release/f'create-{os.getpid()}'
    for k,h in conf['sha'].items():
       dst=tmp/k;dst.parent.mkdir(parents=True,exist_ok=True)
       if k.endswith('.bin')or k.startswith('photos/'):os.link(stage/k,dst)
       else:shutil.copy2(stage/k,dst)
    tmp.replace(site)
 else:assert files(site)==conf['sha']
 save(release/'release.json',conf);save(T/'releaseC.json',conf)
 print('VERIFIED',site,conf['files'],conf['bytes'],digest(release/'release.json'))
def swap(back=False):
 conf=js(release/'release.json');before=(T/'code/serve.B.cjs').read_bytes();after=(T/'code/serve.C.cjs').read_bytes()
 old=R/'ray';src,dest=(site,old)if back else(old,site)
 if back:before,after=after,before
 assert base.resolve()==src and server.read_bytes()==before
 if not back:
    h=files(site);protect(h)
    assert h==conf['sha'] and sha(after)==conf['server'] and other()==conf['api']
    for f in [T/'code/v32c.cjs',T/'code/serve.C.cjs',T/'code/ray.worker.cjs']:subprocess.run(['node','--check',f],check=True)
 t=L/f'.server.{os.getpid()}';t.write_bytes(after);t.chmod(0o644)
 p=L/f'.release.{os.getpid()}';p.symlink_to(dest,target_is_directory=True)
 t.replace(server);p.replace(base)
 print('SWAP',src,'->',base.resolve())
def test():
 conf=js(release/'release.json')
 assert files(site)==conf['sha'] and base.resolve()==site
 assert digest(server)==conf['server'] and other()==conf['api']
 protect(conf['sha'])
 print('PASS',label,conf['files'],conf['bytes'])
if __name__=='__main__':{'snapshot':snapshot,'activate':swap,'rollback':lambda:swap(True),'check':test}[sys.argv[1]]()

