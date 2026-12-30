"""Verify the immutable sources, stage the complete snapshot, then atomically swap the local pointer."""
from emit import *
import shutil,stat
L=O.parent/'local-gsn';stage=V/'studio/ray';release=O/'gsn-v30-release';site=release/'ray'
base=L/'current';server=L/'serve.cjs';label=release.name
def digest(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  while data:=f.read(2**20):h.update(data)
 return h.hexdigest()
def files(folder):
 items=sorted(folder.rglob('*'))
 assert all(not a.is_symlink()and not a.name.startswith('.')for a in items)
 return {str(a.relative_to(folder)):digest(a)for a in items if a.is_file()}
def protect(hashes):
 old=js(Q/'release.json')['sha']
 for k,h in old.items():
    if k.startswith(('data10/','latent/','photos/','w14d/'))or k in ['boot12.js','decode12.js','worker29.js']:
       assert hashes[k]==h,k
 assert not any(k.startswith('parents33/')or k=='bench33.json'for k in hashes)
 proof=js(V/'studio/proof/packs30.json')
 assert not proof['preview'] and set(proof['options'].values())=={'adapt','control','stable'}
 assert proof['worker']==hashes['worker29.js']
 for sc,r in proof['scenes'].items():
    data=js(V/f'predictions/{sc}.json')['methods']
    for k,method in [('w14','W14'),('v30base','V30base'),('v30','V30masked'),('v30stable','Dense45')]:
       s=data[method];pack=r[k]
       assert pack['features']==s['feature'] and pack['W']==s['W'] and pack['adj']==s['adj'],(sc,k,s['W'])
 assert len(proof['scenes'])==20
def record():
 h=files(stage);protect(h)
 size=sum((stage/k).stat().st_size for k in h)
 conf=dict(version=label,sha=h,files=len(h),bytes=size,previous=Q.name,default='scan97/sam2/w14',extension='Dense45',free='V30Observed',models=digest(V/'metrics/freeze.json'),server=digest(V/'code/serve.after.cjs'),api=digest(L/'v30.cjs'))
 return conf
def snapshot():
 assert base.resolve()==Q/'ray'
 assert (V/'code/serve.before.cjs').read_bytes()==server.read_bytes()
 conf=record()
 if not site.exists():
    tmp=release/f'create-{os.getpid()}'
    for k,h in conf['sha'].items():
       dst=tmp/k;dst.parent.mkdir(parents=True,exist_ok=True)
       if k.endswith('.bin')or k.startswith('photos/'):os.link(stage/k,dst)
       else:shutil.copy2(stage/k,dst)
    tmp.replace(site)
 else:assert files(site)==conf['sha']
 save(release/'release.json',conf)
 save(V/'release.json',conf)
 print('VERIFIED',site,conf['files'],conf['bytes'],digest(release/'release.json'))
def swap(back=False):
 conf=js(release/'release.json');before=(V/'code/serve.before.cjs').read_bytes();after=(V/'code/serve.after.cjs').read_bytes()
 old=Q/'ray';src,dest=(site,old)if back else(old,site)
 if back:before,after=after,before
 assert base.resolve()==src and server.read_bytes()==before
 if not back:
    h=files(site);protect(h)
    assert h==conf['sha'] and sha(after)==conf['server'] and digest(L/'v30.cjs')==conf['api']
    for f in [L/'v30.cjs',V/'code/serve.after.cjs']:subprocess.run(['node','--check',f],check=True)
 t=L/f'.server.{os.getpid()}';t.write_bytes(after);t.chmod(0o644)
 p=L/f'.release.{os.getpid()}';p.symlink_to(dest,target_is_directory=True)
 t.replace(server);p.replace(base)
 print('SWAP',src,'->',base.resolve())
def test():
 conf=js(release/'release.json')
 assert files(site)==conf['sha'] and base.resolve()==site
 assert digest(server)==conf['server'] and digest(L/'v30.cjs')==conf['api']
 protect(conf['sha'])
 print('PASS',label,conf['files'],conf['bytes'])
if __name__=='__main__':{'snapshot':snapshot,'activate':swap,'rollback':lambda:swap(True),'check':test}[sys.argv[1]]()
