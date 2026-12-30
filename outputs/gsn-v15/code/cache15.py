"""Apply the existing V11 lossless SAM cache format only to generated full-resolution intermediates.
Never reads for fitting. Every replacement is verified byte for byte and can be restored by pathname."""
from pathlib import Path
import hashlib,os,sys,torch,csv,json,shutil,zipfile,io,numpy as np,stat
Z=Path(__file__).resolve().parents[1]; W=Z.parents[1]/'work/interactive'
index=Z/'metrics/cache15.jsonl'
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(p):
    from cache11_bilinear import decode as old
    return old(p)
def valid(q):
    assert q.resolve()==q and q.is_relative_to(W) and q.parent.name=='semantics' and q.suffix=='.pt' and q.stem.isdigit()
def busy(q):
    for link in Path('/proc').glob('[0-9]*/fd/*'):
        try:
            if os.readlink(link)==str(q):return True
        except OSError:pass
    return False
def verify(restore):
    rows=[json.loads(x)for x in index.read_text().splitlines()]
    total=0
    for r in rows:
        q=W/r['name'];valid(q);p=q.with_suffix('.sam11.npz')
        if q.exists():
            assert sha(q.read_bytes())==r['original'];continue
        assert sha(p.read_bytes())==r['packed']
        a=decode(p);assert sha(a)==r['original']
        if restore and (len(sys.argv)<3 or r['scene']in sys.argv[2:]):
            if shutil.disk_usage(q.parent).free<len(a)+300_000_000:raise RuntimeError('Insufficient space for restore')
            temp=q.with_suffix('.recover15')
            with temp.open('xb')as f:f.write(a);f.flush();os.fsync(f.fileno())
            os.chmod(temp,r['mode']);os.utime(temp,ns=(r['mtime'],r['mtime']))
            assert not q.exists()
            temp.replace(q)
        total+=len(a)-p.stat().st_size
    print('verified',len(rows),total)
@torch.inference_mode()
def pack(limit):
    from a11_pixels import sam_model_registry,SamFeatureExtractor,SAMFeatureExtractorWrapper,FeatureExtractor,PROJECT,load_image
    ck=PROJECT/'libs/segment_anything/sam_vit_h_4b8939.pth'
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    with torch.device('cuda'):sam=sam_model_registry['vit_h']()
    state=torch.load(ck,mmap=True,map_location='cpu',weights_only=True)
    sam.load_state_dict(state,strict=True);del state
    sam.cuda().eval().requires_grad_(False)
    wrapper=SAMFeatureExtractorWrapper({'model_type':'vit_h','upscale':True,'device':'cuda'})
    assert not getattr(wrapper,'valid_grid',False)
    wrapper._extractor=SamFeatureExtractor(sam);wrapper._extractor.upscale.eval().requires_grad_(False)
    pipe=FeatureExtractor(wrapper,{})
    count=saved=0
    for s in ('scan97','horse','garden','bonsai','lounge','truck','room'):
        d=W/('rbf/long/recovered/scan97'if s=='scan97'else 'scenes/'+s+'/scene')
        for q in sorted((d/'semantics').glob('*.pt')):
            if count>=limit:return
            valid(q)
            stat0=q.stat();p=q.with_suffix('.sam11.npz')
            if p.exists()or stat0.st_nlink!=1 or not stat.S_ISREG(stat0.st_mode)or stat0.st_size<2**23:continue
            frames=list((d/'images_undistorted').glob(q.stem+'.*'))
            if len(frames)!=1:continue
            image=load_image(frames[0]);hh,ww=image.shape[:2]
            _,up=wrapper.extract(image);a=pipe._crop_feature(up,(hh,ww)).contiguous()
            assert a.shape[0]==32 and a.dtype==torch.float32
            full=pipe._upsample_to_size(a,(hh,ww)).cpu().numpy()
            old=q.read_bytes()
            with zipfile.ZipFile(io.BytesIO(old))as z:
                names=[i for i in z.infolist()if i.filename.endswith('/data/0')]
                if len(names)!=1 or names[0].compress_type!=zipfile.ZIP_STORED:continue
                raw=z.read(names[0])
            if raw!=full.tobytes():print('preserved unmatched',s,q.name);continue
            i=old[:16384].index(raw[:128])
            assert old[i:i+len(raw)]==raw and len(old)-len(raw)<16384
            sig=sha(old)
            tmp=q.with_suffix('.pack15')
            with tmp.open('xb') as f:
                np.savez(f,native=a.cpu().numpy(),hw=[hh,ww],left=np.frombuffer(old[:i],'u1'),right=np.frombuffer(old[i+len(raw):],'u1'),sha=sig)
                f.flush();os.fsync(f.fileno())
            assert decode(tmp)==old and not p.exists()
            if busy(q)or q.stat().st_ino!=stat0.st_ino or q.stat().st_mtime_ns!=stat0.st_mtime_ns or q.stat().st_nlink!=1:tmp.unlink();continue
            tmp.replace(p)
            record=dict(name=str(q.relative_to(W)),scene=s,original=sig,packed=sha(p.read_bytes()),before=len(old),after=p.stat().st_size,mode=stat.S_IMODE(stat0.st_mode),mtime=stat0.st_mtime_ns)
            with index.open('a')as f:f.write(json.dumps(record)+'\n');f.flush();os.fsync(f.fileno())
            assert q.stat().st_ino==stat0.st_ino and q.stat().st_mtime_ns==stat0.st_mtime_ns
            q.unlink();saved+=len(old)-p.stat().st_size;count+=1
            print(count,s,q.name,saved)
if __name__=='__main__':
    if sys.argv[1]=='pack':pack(int(sys.argv[2]))
    elif sys.argv[1]in('restore','verify'):verify(sys.argv[1]=='restore')
