"""Promote a complete workstation release with one atomic symlink replacement.
Preserves the old immutable synapse blobs and the running listener. Staging
servers for experiments must use a separate loopback port.
"""
from pathlib import Path
import hashlib, json, os, re, sys, urllib.request
base=Path(__file__).resolve().parent
release=sys.argv[1]
assert re.fullmatch('gsn-v[0-9]+',release)
web=(base.parent/'outputs'/release/'ray').resolve(strict=True)
cur=base/'current'
old=cur.resolve(strict=True)
def check(root):
    manifest=json.loads((root/'data10/manifest.json').read_bytes())
    boot=json.loads((root/'boot12.js').read_text().split('=',1)[1].rstrip(';\n'))
    assert boot['packs']==manifest and len(manifest)==112
    for k,r in manifest.items():
        raw=b''.join((root/'data10'/f).read_bytes()for f in r['parts'])
        assert hashlib.sha256(raw).hexdigest()==r['sha']and len(raw)==r['packed'],k
    for k in ('index.html','play12.js','decode12.js','w10splat.js','time12draw.js','cache12.js','studio9.css'):
        assert (root/k).stat().st_size
    return manifest
def switch(dest):
    tmp=base/f'current.{os.getpid()}'
    tmp.symlink_to(dest,target_is_directory=True)
    os.replace(tmp,cur)
m=check(web)
previous=check(old)
for r in previous.values():
    for f in r['parts']:
        here=web/'data10'/f
        if not here.exists():
            assert re.fullmatch(r'[\w-]+-[0-9a-f]{12}-[0-9]+\.bin',f)
            os.link(old/'data10'/f,here)
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
switch(web)
try:
    for file in ('','boot12.js','data10/manifest.json','play12.js','time12draw.js','decode12.js'):
        with opener.open('http://127.0.0.1:8793/'+file,timeout=10)as r:
            assert r.headers['X-GSN-Release']==release and r.read()==(web/(file or 'index.html')).read_bytes()
    print('Verified',release,'http://127.0.0.1:8793/',len(m),'packs')
except BaseException:
    switch(old)
    raise
