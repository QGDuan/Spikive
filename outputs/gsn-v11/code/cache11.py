"""Losslessly DEFLATE older generated graph caches. Preserve .npz API and the original ZIP layout for byte restoration."""
from pathlib import Path
import hashlib,os,stat,struct,io,zipfile,json,sys,base64,shutil
root=Path(__file__).resolve().parents[1]
w=root.parents[1]/'work'
index=root/'metrics/cache11.jsonl'
def fingerprint(x):return hashlib.sha256(x).hexdigest()
def encode(x):return base64.b64encode(x).decode('ascii')
def restore(record,path):
 digest=hashlib.sha256()
 with zipfile.ZipFile(path)as z:
    for head,k in record['pieces']:
        h=base64.b64decode(head);digest.update(h);yield h
        if k is not None:
            a=z.read(k);digest.update(a);yield a
 if digest.hexdigest()!=record['original']:raise ValueError('The cache has changed')
def save(p,data):
 mode=p.stat()
 assert stat.S_ISREG(mode.st_mode) and mode.st_nlink==1 and p.resolve()==p
 tmp=p.with_suffix('.cache11.tmp')
 with tmp.open('xb')as f:
    for part in data:f.write(part)
    f.flush();os.fsync(f.fileno())
 os.chmod(tmp,stat.S_IMODE(mode.st_mode));os.utime(tmp,ns=(mode.st_atime_ns,mode.st_mtime_ns))
 if p.stat().st_ino!=mode.st_ino or p.stat().st_mtime_ns!=mode.st_mtime_ns:raise RuntimeError('In use')
 tmp.replace(p)
def pack(p):
 stat0=p.stat()
 old=p.read_bytes();start=0;parts=[]
 target=io.BytesIO()
 with zipfile.ZipFile(io.BytesIO(old))as src,zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as dst:
    if not all(x.compress_type==0 and x.filename.endswith('.npy') for x in src.infolist()):return
    for x in src.infolist():
        a=x.header_offset+30+sum(struct.unpack_from('<HH',old,x.header_offset+26))
        assert start<a and a-start<4096
        blob=src.read(x);assert old[a:a+len(blob)]==blob
        parts.append([encode(old[start:a]),x.filename]);start=a+len(blob)
        dst.writestr(x.filename,blob)
 assert len(old)-start<100000
 parts.append([encode(old[start:]),None])
 raw=target.getvalue()
 if len(raw)>.98*len(old):return
 record=dict(path=str(p.relative_to(w)),original=fingerprint(old),packed=fingerprint(raw),pieces=parts,before=len(old),after=len(raw))
 assert b''.join(restore(record,io.BytesIO(raw)))==old
 if p.stat().st_mtime_ns!=stat0.st_mtime_ns or p.stat().st_ino!=stat0.st_ino:raise RuntimeError('Cache in use')
 with index.open('a')as log:log.write(json.dumps(record)+'\n');log.flush();os.fsync(log.fileno())
 save(p,[raw])
 print(record['path'],len(old)-len(raw),flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='pack':
    opened=set()
    for fd in Path('/proc').glob('[0-9]*/fd/*'):
        try:opened.add(os.readlink(fd))
        except OSError:pass
    for folder in [w/'interactive',w/'stop']:
        for p in sorted(folder.glob('**/data/*.npz')):
            if p.name not in ('ray.npz','knn.npz','ray_base.npz','knn_base.npz','observations.npz'):continue
            if p.resolve()!=p or p.stat().st_nlink!=1 or str(p)in opened or p.stat().st_size<10**6:continue
            pack(p)
 elif mode in ('verify','restore'):
    records=[json.loads(l)for l in index.read_text().splitlines()]
    total=0
    for r in records:
        p=w/r['path']
        if fingerprint(p.read_bytes())==r['original']:continue
        assert fingerprint(p.read_bytes())==r['packed']
        if mode=='verify':
            assert sum(map(len,restore(r,p)))==r['before']
            total+=r['before']-r['after']
        else:
            assert shutil.disk_usage(p).free>r['before']+300*10**6
            save(p,restore(r,p));assert fingerprint(p.read_bytes())==r['original']
    print(len(records),total)
