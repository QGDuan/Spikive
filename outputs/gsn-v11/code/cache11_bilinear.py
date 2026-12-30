"""Store project-generated SAM1 intermediate feature grids at native resolution, byte-reversible on training hardware."""
from pathlib import Path
import hashlib,csv,os,sys,shutil,zipfile,time,numpy as np,torch
from torch.nn.functional import interpolate
Z=Path(__file__).resolve().parents[1]
W=Z.parents[1]/'work/interactive'
def sha(data):return hashlib.sha256(data).hexdigest()
index=Z/'metrics/cache11_native.csv'
def decode(a):
    with np.load(a)as d:
        x=torch.from_numpy(d['native']).cuda()
        m=interpolate(x[None],size=tuple(d['hw'].tolist()),mode='bilinear',align_corners=False)[0].cpu().numpy()
        old=d['left'].tobytes()+m.tobytes()+d['right'].tobytes()
        assert sha(old)==d['sha'].item()
        return old
def keep(q,x,sc,v):
    q=Path(q)
    if not q.is_file():return
    assert q.resolve().is_relative_to(W) and q.resolve()==q and q.parent.name=='semantics'
    if q.stat().st_nlink!=1 or q.stat().st_size<2**23:return
    rec=known[sc,v]
    if rec['map_equal']!='1':return
    with zipfile.ZipFile(q)as z:
        info=next(i for i in z.infolist()if i.filename.endswith('/data/0'))
        assert info.compress_type==0
        raw=z.read(info)
    assert sha(raw)==rec['output']==rec['old_map']
    original=q.read_bytes();i=original[:16384].index(raw[:128])
    assert original[i:i+len(raw)]==raw and len(original)-len(raw)<16384
    vpath=q.with_suffix('.sam11.npz')
    if vpath.exists():return
    before=q.stat()
    with vpath.open('xb')as out:
        np.savez(out,native=x.detach().cpu().numpy(),hw=[int(rec['full_h']),int(rec['full_w'])],left=np.frombuffer(original[:i],'u1'),right=np.frombuffer(original[i+len(raw):],'u1'),sha=sha(original))
        out.flush();os.fsync(out.fileno())
    assert original==decode(vpath)
    assert before.st_ino==q.stat().st_ino and q.stat().st_mtime_ns==before.st_mtime_ns
    if any(os.path.islink(f)and os.path.realpath(f)==str(q) for f in (x for x in Path('/proc').glob('[0-9]*/fd/*'))):return
    record=dict(path=str(q.relative_to(W)),before=before.st_size,after=vpath.stat().st_size,sha=sha(original),packed=sha(vpath.read_bytes()))
    with index.open('a')as out:
        w=csv.DictWriter(out,fieldnames=list(record))
        if not out.tell():w.writeheader()
        w.writerow(record);out.flush();os.fsync(out)
    q.unlink()
if __name__=='__main__':
    if sys.argv[1]=='pack':
        known={(r['scene'],int(r['view'])):r for r in csv.DictReader((Z/'metrics/a11_pixels.csv').open(encoding='utf-8-sig'))}
        assert len(known)==120
        src=(Z/'code/a11_pixels.py').read_text()
        src=src.replace("6*2**30","8*2**30")
        src=src.replace('   neck=pipe._crop_feature','   keep(d/"semantics"/(p.stem+".pt"),field,sc,v)\n   print(sc,v,flush=True)\n   continue\n   neck=pipe._crop_feature')
        src=src.replace(' save(rows)\nif __name__', ' pass\nif __name__')
        import a11_pixels
        env={**vars(a11_pixels),'keep':keep}
        exec(compile(src,str(Z/'code/a11_pixels.py'),'exec'),env);env['run']()
    elif sys.argv[1]in ('verify','restore'):
        total=0
        rows=list(csv.DictReader(index.open()))
        scenes=set(sys.argv[2:])
        known_scenes={Path(row['path']).parts[1] for row in rows}
        if scenes-known_scenes:raise SystemExit('Unknown scene(s) '+str(scenes-known_scenes))
        if scenes:rows=[row for row in rows if Path(row['path']).parts[1] in scenes]
        if sys.argv[1]=='restore':
            need=sum(int(row['before']) for row in rows if not (W/row['path']).is_file())
            if shutil.disk_usage(W).free < need+300*10**6:
                raise SystemExit(f'Not enough free disk space for {need} bytes. Pass one or more scene names after restore.')
        for row in rows:
            q=W/row['path'];p=q.with_suffix('.sam11.npz')
            assert q.resolve().is_relative_to(W) and sha(p.read_bytes())==row['packed']
            if q.is_file():assert sha(q.read_bytes())==row['sha'];continue
            data=decode(p);assert sha(data)==row['sha']
            if sys.argv[1]=='restore':
                assert shutil.disk_usage(p).free>len(data)+300*10**6
                tmp=q.with_suffix('.restore11');tmp.write_bytes(data);tmp.replace(q)
            else:total+=int(row['before'])-int(row['after'])
        print(total)
