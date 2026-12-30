"""Independent-supervision RGB sensitivity check on V10's 8,140-step cold geometry.
No row IDs, teacher features, heads, train/test images or fitted parameters transferred from the 32 main fits.
The recipes use the same 8 environments. Their camera partitions differ and overlap across studies.
"""
from heads19 import *
import tempfile
V10=ROOT19.parents[1]/'gsn-v10'
sys.path[:0]=[str(V10/'code'),str(V10.parent/'gsn-joint/code')]
import coldpack6 as cold
from r10_pack import decode as decode_cold
COLD=V10/'render/cold/models'
DEST=ROOT19/'cold'
def cold_model(s):
    records=json.loads((cold.STORE/'manifest.json').read_text())
    info,raw,seed=cold.decode(cold.read_data(s,'input',records),s,'input')
    h=raw[:raw.index(b'end_header\n')+11]
    x=np.frombuffer(raw,dtype='<f4',offset=len(h)).reshape(-1,110).copy()
    rec=meta(COLD/s)
    assert sha(raw)==rec['start']==info['ply_sha256']
    data=(COLD/(s+'.zst')).read_bytes()
    assert sha(data)==rec['zstd']
    x[:,:61]=decode_cold(x[:,:61],data)
    assert digest(h,x)==rec['ply_sha'] and sha(x[:,61:93])==rec['feature_sha']
    with tempfile.TemporaryDirectory(dir=R/'tmp')as td:
        path=Path(td)/'model.ply'
        with path.open('xb')as f:
            f.write(h);x.tofile(f)
        m=from_ply(path,3)
    assert digest(h,matrix(x,m))==rec['ply_sha']
    return m,rec
def cold_views(s,test=False):
    root,inputs,_,_,_,photos=cameras(s)
    split=meta(COLD/s)
    train,held=split['train'],split['held']
    assert set(train)=={v for v in photos if int(photos[v]['cold_train'])}
    assert set(held)=={v for v in photos if int(photos[v]['cold_hold'])}
    assert not set(train)&set(held) and not {photos[i]['sha']for i in train}&{photos[i]['sha']for i in held}
    cam={};gt={};zero={}
    for i in (held if test else train):
        inp=inputs[i]
        with Image.open(root/'images_undistorted'/inp[0]) as f:a=np.asarray(f.convert('RGB'),'u1')
        assert sha(a)==photos[i]['sha'] and tuple(a.shape)==(inp[2],inp[1],3)
        gt[i]=torch.tensor(a,device='cuda').permute(2,0,1).contiguous().float().div_(255)
        cam[i]=mkcam(root,inp)
        hw=tuple(a.shape[:2])
        if hw not in zero:zero[hw]=torch.zeros((32,*hw),device='cuda')
        cam[i]._semantic_cpu=cam[i]._semantic_cuda_cache=zero[hw]
    return SimpleNamespace(cam=cam,gt=gt,train=[] if test else train,held=held if test else [],
      window=create_window(11,3).cuda(),bg=torch.zeros(3,device='cuda'),pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False))
def cold_code():
    return dict(**head_code(),**{'cold19.py':sha((ROOT19/'cold19.py').read_bytes())})
def cold_files():
    return dict(**cold_code(),**{f'models/{s}{ext}':sha((DEST/'models'/(s+ext)).read_bytes())for s in SCENES for ext in ['.npz','.json']})
def fit_cold(s):
    torch.cuda.reset_peak_memory_stats()
    tic=time.monotonic()
    m,r=cold_model(s)
    d=cold_views(s)
    assert set(d.gt)==set(d.train)==set(r['train'])
    data=pool(m,d,d.train)
    states={};loss={}
    for arm,mode in HEADS.items():
        net,v=train_net(data,mode,steps=STEPS)
        loss[arm]=v
        for k,w in net.state_dict().items():
            states[arm+'/'+k]=w.cpu().numpy()
    b=io.BytesIO();np.savez(b,**states)
    blob=b.getvalue()
    p=DEST/'models'/s
    write(p.with_suffix('.npz'),blob)
    rec=dict(**r,method='cold RGB, frozen 8140, same 512 updates as main',fit=cold_code(),payload_sha=sha(blob),loss=loss,
       sealed=stamp(),seconds=round(time.monotonic()-tic,3),peak_mib=torch.cuda.max_memory_reserved()/2**20)
    write(p.with_suffix('.json'),json.dumps(rec,indent=1).encode())
    print('cold',s,rec['n'],rec['seconds'],rec['peak_mib'],rec['sealed'],flush=True)
def seal_cold():
    assert json.loads((ROOT19/'lock_heads.json').read_text())['files']==head_lock()
    assert (ROOT19/'lock_dc.json').exists()
    assert not (DEST/'lock.json').exists()
    (DEST/'models').mkdir(exist_ok=True,parents=True)
    begin=stamp();code=cold_code()
    print('independent supervision. frozen 8140. R19 primary. B19 C19 O19 ablations. External mean R19 from other environments as a sensitivity check only.',begin,code,flush=True)
    for s in SCENES:
        p=DEST/'models'/s
        if p.with_suffix('.json').exists():
            assert meta(p)['fit']==code and meta(p)['payload_sha']==sha(p.with_suffix('.npz').read_bytes())
            continue
        fit_cold(s);gc.collect();torch.cuda.empty_cache()
    assert code==cold_code()
    lock=dict(start=begin,sealed=stamp(),main='R19',base='V10 cold 8140',arms=HEADS,files=cold_files(),
      protocol='Separate 230 train / 49 held supervision, same 512 steps. No teacher or primary-branch weights. Additional LeaveOut mean excludes both room/lounge together.')
    write(DEST/'lock.json',json.dumps(lock,indent=1).encode())
    print('cold sealed',lock['sealed'])
if __name__=='__main__':
    driver=init19()
    seal_cold()
