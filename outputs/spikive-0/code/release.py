"""Offline and HTTP content checks. Switch only between these two immutable targets."""
from base import *
import urllib.request,urllib.error,concurrent.futures,subprocess,shutil
L=O.parent/'local-gsn';link=L/'current';qa=N/'qa'
server=L/'serve.cjs';manifest=S.parent/'release.json';prev=A.parent/'release.json'
def digest(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def pool(fn,x):
 with concurrent.futures.ThreadPoolExecutor(4)as w:return list(w.map(fn,x))
def files(root):
 def file(p):
    assert p.is_file() and not p.is_symlink()
    with p.open('rb')as f:return str(p.relative_to(root)),digest(f)
 return dict(pool(file,sorted(x for x in root.rglob('*') if not x.is_dir())))
def prune():
 assert link.resolve()==A and not manifest.exists()
 path=qa/'retired.txt'
 if not path.exists():shutil.copyfile(N/'ui/assets-unreferenced.txt',path)
 skip=path.read_text().splitlines()
 assert len(set(skip))==len(skip)==200
 prior=read(prev)['sha']
 for q in skip:
    assert q.startswith(('w14d/','rgb31/')) or q in ['geometry28.js','names29.js','optics31.js','worker18.js']
    assert q in prior and (A/q).is_file()
    p=S/q
    if p.exists():
        assert hs(p)==hs(A/q)==prior[q]
        p.unlink() # Only the detached staging copy or this new hard link. The archive is immutable.
 assert all((A/q).is_file() and not(S/q).exists() for q in skip)
 if (S/'rgb31').exists():(S/'rgb31').rmdir()
 print('omitted staging paths',len(skip))
def verify_base():
 old=read(prev);assert old['sha']==files(A)
 print('archived release exact',len(old['sha']),flush=True)
 return old
def build():
 assert link.resolve()==A
 old=verify_base()
 subprocess.run([sys.executable,'-B',N/'ui/assets.py'],env=dict(os.environ,VERIFY_SHA='1',REQUIRE_COMPLETE='1'),check=True,cwd=N)
 for step in ('decoders','predictions'):
    subprocess.run(['sha256sum','--quiet','-c',qa/f'{step}.sha256'],check=True,cwd=N)
 tree=files(S)
 assert not set((qa/'retired.txt').read_text().splitlines())&tree.keys()
 for p,h in old['sha'].items():
    if p in tree and ('/' in p or p in ['boot12.js','graph18.js','heads18.js','colors29.js']):assert h==tree[p],p
 assert all(p in tree for p in old['sha'] if p.startswith(('data10/','data33/','photos/','color29/')))
 js=(S/'joint01.js').read_text()
 blob=json.loads(js.split('=',1)[1].strip().rstrip(';'))
 assert set(blob)=={'v0.1','v0.1-m'}
 for v,d in blob.items():
    assert sorted(d)==scenes
    for s,x in d.items():assert x==read(N/'net'/('M'if v.endswith('-m') else 'U')/(s+'.json'))
 info=dict(version=S.parent.name,sha=tree,files=len(tree),bytes=sum((S/f).stat().st_size for f in tree),previous=A.parent.name,default='V0.0',decoder=['V0.0','V0.1','V0.1-M'],scenes=len(scenes),training='SAM2',server=hs(server),archived=hs(prev),predictions=hs(qa/'predictions.sha256'),decoders=hs(qa/'decoders.sha256'))
 if manifest.exists():assert read(manifest)==info
 else:save(manifest,info)
 print('manifest',len(tree),info['bytes'],hs(manifest),flush=True)
def http(port,all_files=True):
 rel=read(manifest);assert rel['server']==hs(server)
 src=f'http://127.0.0.1:{port}/'
 def test(p):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(src+p,timeout=40) as r:
        assert r.headers['X-GSN-Release']==rel['version'],(p,r.headers['X-GSN-Release'])
        assert digest(r)==rel['sha'][p or 'index.html'],p
        return int(r.headers['Content-Length'])
 test('')
 targets=sorted(rel['sha']) if all_files else ['index.html','boot33.js','plans30.js','worker29.js','joint01.js','dataset29.js','play29.js']
 b=sum(pool(test,targets))
 if all_files:assert b==rel['bytes']
 for p in ['api/free33/test','api/free32/test','api/free30/test','worker18.js','optics31.js']:
    try:urllib.request.build_opener(urllib.request.ProxyHandler({})).open(src+p,timeout=10)
    except urllib.error.HTTPError as e:assert e.code==404
    else:raise RuntimeError(p)
 record=dict(port=port,version=rel['version'],count=len(targets),bytes=b,manifest=hs(manifest),all=all_files)
 print(record,flush=True)
 if all_files and not(N/'evidence.sha256').exists():save(qa/f'http-{port}.json',record)
def point(before,after):
 assert link.is_symlink() and link.resolve()==before
 tmp=L/f'.activate-{os.getpid()}'
 tmp.symlink_to(after);assert tmp.resolve(strict=True)==after;tmp.replace(link)
 assert link.resolve(strict=True)==after
if __name__=='__main__':
 op=sys.argv[1]
 if op=='prune':prune()
 elif op=='prepare':
    build();http(18701)
 elif op=='activate':
    assert read(qa/'http-18701.json')['manifest']==hs(manifest)
    assert read(manifest)['sha']==files(S)
    point(A,S)
    try:http(8793,False);http(8793)
    except BaseException:point(S,A);raise
 elif op=='rollback':verify_base();point(S,A)
 elif op=='verify':
    assert link.resolve()==S and read(manifest)['sha']==files(S)
    verify_base();http(8793)
 else:raise ValueError(op)
