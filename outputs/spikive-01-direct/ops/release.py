"""Stage, verify and activate this specific four-model release without modifying its predecessor."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from base import *
import urllib.request,urllib.error,concurrent.futures,subprocess
A=O/'gsn-v0-1-release/ray'
L=O.parent/'local-gsn'
link=L/'current'
qa=C/'qa'
server=L/'serve.cjs'
manifest=S.parent/'release.json'
prev=A.parent/'release.json'
def hs(p):
    with p.open('rb') as f: return digest(f)

def digest(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def pool(fn,x):
    with concurrent.futures.ThreadPoolExecutor(4) as w:return list(w.map(fn,x))

def files(root):
    def file(p):
        assert p.is_file() and not p.is_symlink()
        return str(p.relative_to(root)),hs(p)
    return dict(pool(file,sorted(x for x in root.rglob('*') if not x.is_dir())))

def verify_base():
    old=read(prev)
    assert old['sha']==files(A)
    print('archived release exact',len(old['sha']),flush=True)
    return old

def build():
    assert link.resolve()==A
    old=verify_base()
    subprocess.run(['node',C/'ui/verify.cjs'],check=True)
    receipt=read(C/'ui/preview/confirmed.json')
    assert receipt['pass'] and receipt['orderedIDs']==receipt['membership']==116 and receipt['scenes']==28
    for step in ('train','decoders','predictions'):
        subprocess.run(['sha256sum','--quiet','-c',qa/f'{step}.sha256'],check=True,cwd=C)
    tree=files(S)
    for p,h in old['sha'].items():
        assert p in tree
        if '/' in p or p in read(C/'ui/verified.json')['protected']: assert h==tree[p],p
    obj=json.loads((S/'joint01.js').read_text().split('=',1)[1].strip().rstrip(';'))
    assert set(obj)=={'v0.1','v0.0-wb','v0.1-m'}
    for s in scenes:
        assert obj['v0.1'][s]==read(N/f'net/U/{s}.json')
        assert obj['v0.0-wb'][s]==dict(read(N/f'net/M/{s}.json'),version='v0.0-wb')
        assert obj['v0.1-m'][s]==read(C/f'net/{s}.json')
    assert set(tree)-set(old['sha'])=={'joint01/'+p for z in obj['v0.1-m'].values() for p in z['parts']}
    info=dict(version=S.parent.name,sha=tree,files=len(tree),bytes=sum((S/f).stat().st_size for f in tree),
              previous=A.parent.name,default='V0.0',decoder=['V0.0','V0.1','V0.0-WB','V0.1M'],
              scenes=len(scenes),training='SAM2',server=hs(server),archived=hs(prev),
              predictions=hs(qa/'predictions.sha256'),decoders=hs(qa/'decoders.sha256'))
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
 if all_files and not(C/'evidence.sha256').exists():save(qa/f'http-{port}.json',record)
def point(before,after):
 assert link.is_symlink() and link.resolve()==before
 tmp=L/f'.activate-{os.getpid()}'
 tmp.symlink_to(after);assert tmp.resolve(strict=True)==after;tmp.replace(link)
 assert link.resolve(strict=True)==after
if __name__=='__main__':
 op=sys.argv[1]
 if op=='prepare':build();http(18702)
 elif op=='activate':
    assert read(qa/'http-18702.json')['manifest']==hs(manifest)
    assert read(manifest)['sha']==files(S)
    point(A,S)
    try:http(8793,False);http(8793)
    except BaseException:point(S,A);raise
 elif op=='rollback':verify_base();point(S,A)
 elif op=='verify':
    assert link.resolve()==S and read(manifest)['sha']==files(S)
    verify_base();http(8793)
 else:raise ValueError(op)
