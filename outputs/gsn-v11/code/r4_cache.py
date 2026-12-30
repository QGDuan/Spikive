"""Persist only the requested official C-RADIOv4-H, never the SO test or text shard."""
import hashlib,json,shutil
from r4_fetch import D,fetch,cache
metadata={'config.json':'9f31f6813777569073d6e6cdcbc0a1fb73f38503',
          'preprocessor_config.json':'005782cf4a3da74a8e0503e1bd7305525dc520f8'}
def save():
    repo,name,n,h=fetch.weights['v4h']
    cache.mkdir(exist_ok=True,parents=True)
    for path,oid in metadata.items():
        dest=cache/path
        data=dest.read_bytes() if dest.exists() else fetch.get(repo,path)
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==oid
        if not dest.exists():dest.write_bytes(data)
    src=D/'v4h'/name
    dest=cache/name
    if not dest.exists():
        assert fetch.digest(src)==h and shutil.disk_usage(cache).free>n+2**30
        tmp=dest.with_suffix('.partial')
        shutil.copyfile(src,tmp)
        assert fetch.digest(tmp)==h
        tmp.replace(dest)
    assert fetch.digest(dest)==h
    cfg=dict(repo=repo[0],revision=repo[1],weights=name,sha256=h,bytes=n,
             metadata={k:fetch.digest(cache/k)for k in metadata})
    manifest=cache/'gsn_provenance.json'
    if manifest.exists():assert json.loads(manifest.read_text())==cfg
    else:manifest.write_text(json.dumps(cfg,indent=2)+'\n')
    print(cache,cfg)
if __name__=='__main__':save()
