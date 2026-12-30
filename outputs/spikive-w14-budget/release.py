"""Seal a staged four-version workbench and check the original localhost entry point."""
from pathlib import Path
import os, hashlib, json, sys, shutil, re, subprocess, urllib.request, concurrent.futures, contextlib, http.server, threading

APP=Path(__file__).resolve().parent
O=APP.parent
R=O/'gsn-v02-budget-release/ray'
MAN=R.parent/'release.json'
L=O.parent/'local-gsn'
LIVE=L/'current'
def load(p):return json.loads(p.read_bytes())
def write(p,d):
    temp=p.with_suffix('.new')
    temp.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
    temp.replace(p)
def digest(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def sha(p):
    with p.open('rb') as f:return digest(f)
def parallel(func,values):
    with concurrent.futures.ThreadPoolExecutor(4) as pool:return list(pool.map(func,values))
def hashes(root):
    entries=sorted(f for f in root.rglob('*') if not f.is_dir())
    assert all(f.is_file() and not f.is_symlink() for f in entries)
    return dict(parallel(lambda f:(str(f.relative_to(root)),sha(f)),entries))
def audit():
    entries=load(APP/'catalog.json')
    assert len(entries)==28
    assert entries==json.loads((R/'budget14.js').read_text().split('const BudgetModels=')[1].strip().rstrip(';'))
    versions=['v0.0','v0.1','v0.2','v0.3']
    graphs=['w14','clean']
    rounds=['matched']
    assets=set()
    def register(p):
        parts=[R/'joint01'/name for name in p['parts']]
        assert all(f.parent==R/'joint01' and f.is_file() for f in parts)
        assert hashlib.sha256(b''.join(f.read_bytes() for f in parts)).hexdigest()==p['sha']
        assets.update(parts)
    training={}
    for s,d in entries.items():
        assert list(d['graphs'])==graphs and list(d['rounds'])==rounds
        if 'shared' in d:register(d['shared'])
        for g in d['graphs'].values():register(g)
        for r,vs in d['rounds'].items():
            assert list(vs)==versions
            for v,p in vs.items():
                register(p)
                assert set(p['bindings'])==set(graphs)
                for name,g in d['graphs'].items():
                    assert hashlib.sha256('|'.join([s,r,v,name,g['sha'],p['sha']]).encode()).hexdigest()==p['bindings'][name]
                f=APP/'fit'/r/s/(v+'.json')
                model=load(f)
                assert model['version']==v and model['s']==s and not model['flags']['mask']
                assert model['flags']==dict(joint=v!='v0.0',mlp=v in ('v0.2','v0.3'),context=v=='v0.3',mask=False)
                training[f'{s}/{r}/{v}']=sha(f)
    assert len(training)==112==len(list((APP/'fit').glob('*/*/*.json')))
    assert set((R/'joint01').iterdir())==assets
    html=(R/'index.html').read_text()
    options=html.split('id="decoder28"',1)[1].split('</select>',1)[0]
    assert re.findall(r'<option value="([^"]+)"',options)==versions
    assert 'iterations02' not in html and '续训' not in html
    tree=hashes(R)
    for f in R.iterdir():
        if f.suffix not in ['.html','.js','.css']:continue
        if f.suffix=='.js':subprocess.run(['node','--check',f],check=True)
        for name,h in re.findall(r'([a-z0-9.-]+\.(?:js|css))\?v=([0-9a-f]+)',f.read_text(),re.I):
            assert tree[name].startswith(h),(f,name,h)
    return dict(version=R.parent.name,sha=tree,files=len(tree),default='v0.0',scenes=len(entries),
             server=sha(L/'serve.cjs'),training=training,decoders=versions,rounds=rounds,graphs=graphs,
             baseline=dict(version='v0.0',graph='w14',steps='matched'),
             propagation={k:dict(policy='W14',terminal='sphere',maskLoss=False,joint=k!='v0.0',mlp=k in ('v0.2','v0.3'),attention=k=='v0.3') for k in versions},
             bytes=sum((R/k).stat().st_size for k in tree))
def seal():
    assert LIVE.resolve()!=R.resolve(), 'Use a staging copy'
    obj=audit()
    write(MAN,obj)
    print('Checked',len(obj['training']),obj['files'],sha(MAN))
def verify():
    r=load(MAN)
    assert r==audit()
    return r
def verify_http(port,full=True,root=R):
    manifest=root.parent/'release.json'
    r=load(manifest)
    def readfile(name):
        url='http://127.0.0.1:'+str(port)+'/'+name
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(url,timeout=60) as conn:
            assert conn.headers['X-GSN-Release']==root.parent.name
            assert digest(conn)==r['sha'][name or 'index.html'],name
            return int(conn.headers['Content-Length'])
    readfile('')
    names=sorted(r['sha']) if full else sorted(r.get('changed',['index.html','play29.js','worker29.js']))
    n=sum(parallel(readfile,names))
    if full:assert n==r['bytes']
    proof=dict(version=r['version'],port=port,count=len(names),bytes=n,manifest=sha(manifest),all=full)
    if full and root==R:write(APP/f'http-{port}.json',proof)
    print('HTTP verified',proof,flush=True)
def preview():
    verify()
    class Preview(http.server.SimpleHTTPRequestHandler):
        def __init__(self,*a,**kw):super().__init__(*a,directory=str(R),**kw)
        def end_headers(self):
            self.send_header('X-GSN-Release',R.parent.name)
            self.send_header('Cache-Control','no-cache')
            super().end_headers()
        def log_message(self,*a):pass
        def list_directory(self,*a):self.send_error(404)
    with http.server.ThreadingHTTPServer(('127.0.0.1',18704),Preview) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            seen=APP/'http-18704.json'
            existing=seen.is_file() and load(seen)['manifest']==sha(MAN) and load(seen)['all']
            verify_http(18704,not existing)
            subprocess.run(['node',APP/'browser.cjs','18704'],cwd=APP,check=True)
        finally:server.shutdown()
def online():
    assert LIVE.resolve()==R.resolve()
    verify()
    verify_http(8793)
    subprocess.run(['node',APP/'browser.cjs','8793'],cwd=APP,check=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    {'seal':seal,'preview':preview,'verify':online}[sys.argv[1]]()
