"""Immutable production snapshot, verified rollback. Never rewrite the W14 archive or its linked assets."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from baseline import *
import shutil
L=O.parent/'local-gsn';stage=T/'studio/ray';R=O/'gsn-v30-release';release=O/'gsn-v31-release';site=release/'ray'
base=L/'current';server=L/'serve.cjs';label=release.name;manifest=T/'studio/proof/manifestC.json'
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
 for k,h in old.items():
    if k.startswith(('data10/','latent/','photos/','color29/','edges/','data33/'))or k in ['boot12.js','decode12.js','worker29.js','worker18.js']:
       assert hashes[k]==h,k
    if k.startswith('w14d/')and k in hashes:assert hashes[k]==h,k
 proof=js(manifest)
 assert proof['version']==label and proof['optics']==20 and hashes==proof['sha']
 assert hashes['worker29.js']==digest(Q/'ray/worker29.js')
 assert len(js(T/'judge/seeds.json'))==len(list((T/'free/data').glob('*.json')))==28
 for s in js(T/'judge/seeds.json'):
    if s.startswith('d_'):
       origin=js(Path((_sp_data + '/spikive-v31/color'))/s/'sam2.json')
       assert js(T/f'studio/proof/optical/{s}.json')['ply']==origin['ply_sha']
    assert js(T/f'free/data/{s}.json')['source']==js(V/f'free/data/{s}.json')['source']
def other():
 paths=[T/f'code/{k}.cjs' for k in ['v31','ray.worker']]+[T/'raypick/layers.node',T/'raypick/receptor.cjs',T/'free/qa/freeze.json',L/'v30.cjs']
 paths+=[T/'code/service.py',T/'study/live.json',T/'free/qa/primary-freeze.json',T/'metrics/support.txt']+sorted((T/'study/live').glob('*.json'))+sorted((T/'free/code').glob('*.py'))
 paths+=sorted((T/'raypick').glob('*.u8'))+sorted((T/'free/data').glob('*.json'))
 paths+=[T/'code/plus.py',T/'code/v31c.cjs',T/'policy.json']+sorted((T/'policy').glob('*.json'))
 return {str(p.relative_to(O.parent)):digest(p)for p in paths}
def swap(back=False):
 conf=js(release/'release.json');before=(T/'code/serve.before.cjs').read_bytes();after=(T/'code/serve.final.cjs').read_bytes()
 old=R/'ray';src,dest=(site,old)if back else(old,site)
 if back:before,after=after,before
 assert base.resolve()==src and server.read_bytes()==before
 if not back:
    h=files(site);protect(h)
    assert h==conf['sha'] and sha(after)==conf['server'] and other()==conf['api']
    for f in [T/'code/v31c.cjs',T/'code/serve.final.cjs',T/'code/ray.worker.cjs']:subprocess.run(['node','--check',f],check=True)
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
def snapshot():
 from initial import test as first_test
 first_test()
 previous=js(release/'release.json');first=release/'initial'
 assert not first.exists()
 assert js(T/'release.json')==previous
 for f in [T/'code/v31c.cjs',T/'code/serve.final.cjs']:subprocess.run(['node','--check',f],check=True)
 h=files(stage);protect(h)
 assert h.keys()==previous['sha'].keys()
 changed={k for k in h if h[k]!=previous['sha'][k]}
 assert changed=={'plans30.js','play29.js','index.html'},changed
 assert len(js(T/'policy.json')['models'])==28 and (T/'logs/c-preflight.log').read_text().strip().endswith(' 220')
 conf=dict(previous,sha=h,api=other(),bytes=sum((stage/k).stat().st_size for k in h),
           posthoc=['V31R','V31C'],server=digest(T/'code/serve.final.cjs'))
 temp=release/f'candidate-{os.getpid()}'
 for k in h:
    dst=temp/'ray'/k;dst.parent.mkdir(parents=True,exist_ok=True)
    if k in changed:shutil.copy2(stage/k,dst)
    else:os.link(site/k,dst)
 assert files(temp/'ray')==h
 save(temp/'release.json',previous)
 save(temp/'next.json',conf)
 temp.rename(first)
 print('VERIFIED',changed,flush=True)
def upgrade():
 # Exchange directory entries under the one fixed web root. Old content remains available for audit.
 import ctypes
 first=release/'initial';cfg=js(first/'next.json')
 assert base.resolve()==site and js(first/'release.json')==js(release/'release.json')
 assert files(first/'ray')==cfg['sha'] and other()==cfg['api'] and digest(server)==js(first/'release.json')['server']
 after=(T/'code/serve.final.cjs').read_bytes();assert sha(after)==cfg['server']
 temp=L/f'.server.{os.getpid()}';temp.write_bytes(after);temp.chmod(0o644)
 change=ctypes.CDLL(None,use_errno=True).renameat2
 change.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
 if change(-100,os.fsencode(site),-100,os.fsencode(first/'ray'),2):
    raise OSError(ctypes.get_errno(),'atomic exchange failed')
 temp.replace(server)
 save(release/'release.json',cfg);save(T/'release.json',cfg)
 print('V31C READY',site,flush=True)
if __name__=='__main__':{'snapshot':snapshot,'upgrade':upgrade,'activate':swap,'rollback':lambda:swap(True),'check':test}[sys.argv[1]]()
