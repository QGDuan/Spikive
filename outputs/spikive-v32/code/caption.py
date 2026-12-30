"""Atomically swap two verified copies. Only the workbench's export caption and its cache key may differ."""
import ctypes
from releaseC import *
candidate=T/'capture/ray'
proof=T/'capture/proof/manifest.json'
original=T/'releaseC.json'
current=T/'release-final.json'
stage2=release/'caption-backup'
def freeze():
    test()
    a=js(original);assert a==js(release/'release.json')
    h=files(candidate);m=js(proof)
    assert h==m['sha'] and h.keys()==a['sha'].keys()and m['version']==a['version']
    assert sorted(k for k in h if h[k]!=a['sha'][k])==['index.html','play29.js']
    p='play29.js'
    src=(site/p).read_bytes();dst=(candidate/p).read_bytes()
    assert src.partition(b'function capture12(')[0]==dst.partition(b'function capture12(')[0]
    assert src.split(b'const localMode')[1:]==dst.split(b'const localMode')[1:]
    assert (site/'index.html').read_text().replace(a['sha'][p][:16],h[p][:16])==(candidate/'index.html').read_text()
    subprocess.run(['node','--check',str(candidate/p)],check=True)
    conf=dict(a,sha=h,bytes=sum((candidate/k).stat().st_size for k in h),caption=True)
    stage2.mkdir(exist_ok=False);tmp=stage2/'ray';tmp.mkdir()
    for k in h:
        target=tmp/k;target.parent.mkdir(parents=True,exist_ok=True)
        if k.endswith('.bin')or k.startswith('photos/'):os.link(candidate/k,target)
        else:shutil.copy2(candidate/k,target)
    save(current,conf)
    print('CAPTIONS',conf['files'],[k for k in h if h[k]!=a['sha'][k]])
def apply(back=False):
    a,b=js(original),js(current)
    if back:a,b=b,a
    assert base.resolve()==site and js(release/'release.json')==a and digest(server)==b['server']==a['server']
    assert files(site)==a['sha'] and files(stage2/'ray')==b['sha'] and other()==b['api']==a['api']
    fn=ctypes.CDLL(None,use_errno=True).renameat2
    fn.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    if fn(-100,os.fsencode(site),-100,os.fsencode(stage2/'ray'),2):
        raise OSError(ctypes.get_errno(),'atomic switch failed')
    save(release/'release.json',b)
    print('ACTIVE',digest(release/'release.json'),b.get('caption',False))
def check():
    m=js(current)
    assert m==js(release/'release.json') and m['sha']==js(proof)['sha']==files(site)
    assert base.resolve()==site and digest(server)==m['server'] and other()==m['api']
    x=js(R/'release.json')['sha']
    assert set(k for k in x if x[k]!=m['sha'][k])<=set(['index.html','play29.js','prompts29.js','plans30.js'])
    print('PASS',m['version'],m['files'],m['bytes'],base.resolve())
if __name__=='__main__':{'freeze':freeze,'apply':apply,'rollback':lambda:apply(True),'check':check}[sys.argv[1]]()

