"""Materialize each new model on the V10 splats, verify, then replace ONLY versioned symlinks in this experiment."""
from vq11 import *
G=Path('/dev/shm/gsn11')
base=Z/'ply'
def source(s,t):
 if t=='dinov3':
    p=G/f'dino11/features/{s}_L.bin';r=next(csv.DictReader((Z/f'metrics/d311_sources_{s}.csv').open(encoding='utf-8-sig')))
    return p,'DINOv3 ViT-L/16',r['sha']
 if t=='sam2':
    r=next(x for x in csv.DictReader((Z/'metrics/m311_s2.csv').open(encoding='utf-8-sig'))if x['scene']==s)
    return G/f's2up/{s}.bin','SAM2.1 Hiera Large',r['field']
 if t=='radio':
    p=Path(os.getenv('R4_SOURCE',str(G/'radio4/features')))/(s+'.bin')
    for _ in range(240):
        r=next((x for x in csv.DictReader((Z/'metrics/r4_fields.csv').open(encoding='utf-8-sig'))if x['scene']==s and x['model']=='C-RADIOv4-H'),None)
        if r:return p,r['model'],r['sha']
        time.sleep(1)
    raise FileNotFoundError(p)
def build(s,t):
 name=f'{s}/{t}.ply';src=OLD/'ply'/name;dest=base/name
 path,backbone,h=source(s,t)
 m=json.loads(src.with_suffix('.json').read_text())
 old=m['ply_sha']
 data=np.fromfile(path,'<f4').reshape(m['n'],32)
 assert sha(data)==h
 with src.open('rb')as f:
    header=f.read(m['header']);a=np.fromfile(f,'<f4').reshape(m['n'],110)
 assert sha(a[:,:61])==m['geometry_sha'] and sha(a[:,61:93])==m['feature_sha']
 assert np.array_equal(np.any(data!=0,axis=1),np.any(a[:,61:93]!=0,axis=1))
 a[:,61:93]=data
 d=hashlib.sha256(header);d.update(a)
 m.update(backbone=backbone,ply_sha=d.hexdigest(),feature_sha=h)
 if dest.is_symlink():
    assert dest.resolve()==src.resolve() and sha(src.read_bytes())==old
    for _ in range(400):
        if shutil.disk_usage(base).free>m['bytes']+1300*10**6:break
        time.sleep(1.)
    else:raise RuntimeError('insufficient disk space')
    tmp=dest.with_suffix('.upgrade')
    with tmp.open('xb')as f:
        f.write(header);a.tofile(f);f.flush();os.fsync(f.fileno())
    assert sha(tmp.read_bytes())==m['ply_sha']
    tmp.replace(dest)
 assert sha(dest.read_bytes())==m['ply_sha'] and sha(src.read_bytes())==old
 tmp=dest.with_suffix('.meta');tmp.write_text(json.dumps(m,indent=2));tmp.replace(dest.with_suffix('.json'))
 print('verified full',s,t,h[:10],flush=True)
def encode(st):
 s,t=st
 k=s+'-'+t;folder=base/s
 m=json.loads((folder/(t+'.json')).read_text())
 n=m['n'];g=packs[s+'-gs']
 a=np.memmap(folder/(t+'.ply'),'<f4',mode='r',offset=m['header'],shape=(n,110))
 f=a[:,61:93].copy();assert sha(f)==m['feature_sha']
 p=unpack(read(g),g,'order');x=f[p];x/=np.maximum(1.e-8,np.linalg.norm(x,axis=1,keepdims=True))
 levels=int(os.getenv('VQ_LEVELS','16'))
 book,codes,res=quantize(x,levels=levels,rounds=8,refine=1)
 live=np.any(x,1);r=np.zeros_like(x)
 for i in range(levels):r+=book[i,codes[i]]
 mean,p05=checkcos(r,x,live)
 assert not np.any(r[~live])
 pub=Pack();pub.add('books',book);pub.add('codes',codes)
 packed=pub.save(n,temp,k)
 row=dict(tag=k,n=n,nonzero=int(live.sum()),levels=levels,cosine=mean,p05=p05,packed=packed,field=m['feature_sha'])
 print(row,flush=True);return row
def table():
 rows=[]
 for sc in SCENES:
    for t in TEACHERS:
        q=json.loads((base/sc/(t+'.json')).read_text())
        q['backbone']=q.get('backbone','SAM1 ViT-H'if t=='sam1'else'v10')
        q['projection']=q.get('projection',dict(sam1='native32',sam2='joint 288->32',dinov3='1024->32 RGB-guided',radio='1280->32')[t])
        rows.append(q)
 with (base/'index.csv').open('w')as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
 op=sys.argv[1]
 if op=='index':table()
 for t in sys.argv[2:]:
    if op=='export':
        for sc in SCENES:build(sc,t)
    elif op=='codec':
        with ProcessPoolExecutor(max_workers=4)as pool:rows=list(pool.map(encode,[(s,t)for s in SCENES]))
        with open(Z/f'metrics/rvq11_new_{t}.csv','w')as o:
            w=csv.DictWriter(o,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
