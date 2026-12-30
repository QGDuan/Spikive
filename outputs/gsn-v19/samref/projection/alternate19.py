"""After-lock alternate camera export from archived ordered 3-D IDs. No SAM2 or label mask is loaded."""
from pathlib import Path
import gc,sys,time
from collections import defaultdict
from types import SimpleNamespace
OUTDIR=Path(__file__).resolve().parent
sys.path.insert(0,str(OUTDIR.parents[1]/'eval'))
from common19 import *
from lock19 import verify
from score19 import loadout,setup_device,torch,cv2,cam,mkcam,render,from_ply
DEST=Path('/dev/shm/gsn19/gsalt')
@torch.no_grad()
def render_one(s,t,geom,tags):
    started=time.monotonic()
    fields=ply(s,t,geom)
    q=q19(s,'blind')
    secondary=[x for x in expand(q)if not x['source']]
    nalt=len(secondary)
    data=json.loads(inp(s,t,geom,'blind').read_bytes())
    assert data['scene']==s and data['teacher']==t and sha(fields.read_bytes())==data['ply_sha']
    n=data['n']; ledgers={}; old={}
    proofs={int(r['view']):r for r in read(HERE/f'proof/{prefix(s,t,geom)}_alpha.csv')}
    jobs=defaultdict(list)
    for tag in tags:
        path=pathcsv(s,t,tag,'blind')
        info=json.loads(path.with_suffix('.json').read_bytes())
        assert info['sha']==sha(path.read_bytes()) and info['pred']==sha(npout(s,t,tag,'blind').read_bytes())
        records=[r for r in readz(path) if r['source']=='False']
        assert len(records)==nalt
        if tag in ('U18','U19'):
            with np.load(R/f'paired/{prefix(s,t,tag)}.npz')as f:old[tag]={k:f[k]for k in f.files}
        fixed=loadout(s,t,geom,tag,'blind',q,n)
        for x,row in zip(secondary,records,strict=True):
            ids,trace=fixed[x['q']]
            assert x['view']!=x['src']
            assert all(str(x[k])==row[k] for k in ('q','src','view','x','y'))
            assert trace['id_sha']==row['id_sha']
            jobs[x['view']].append((tag,x['q'],ids,row))
    model=from_ply(fields,3)
    assert len(model._xyz)==n
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda');color=torch.zeros(n,3,device='cuda')
    masks={k:{} for k in tags}
    for v,work in jobs.items():
        c=cam(s,v)
        camera=mkcam(None,(f'{v:04d}.png',*c[1:]))
        proof=proofs[v]
        assert (int(proof['w']),int(proof['h']))==tuple(c[1:3]) and proof['ply_sha']==data['ply_sha']
        for i in range(0,len(work),3):
            pieces=work[i:i+3];color.zero_()
            for j,(_,_,ids,_) in enumerate(pieces):
                if len(ids):color[torch.as_tensor(ids,dtype=torch.long,device='cuda'),j]=1.
            frame=render(camera,model,pipe,bg,override_color=color)
            if i==0:assert sha(frame['rend_alpha'][0].cpu().numpy())==proof['alpha_sha']
            assert torch.isfinite(frame['render']).all()
            cuts=(frame['render']>=.5).cpu().numpy()
            assert cuts.shape==(3,c[2],c[1])
            del frame
            for j,(tag,z,_,row) in enumerate(pieces):
                key=f'{z}_{v}'
                assert key not in masks[tag] and int(row['px'])==int(np.count_nonzero(cuts[j]))
                bits=np.packbits(cuts[j]);masks[tag][key]=bits
                if tag in old:assert np.array_equal(old[tag][key],bits),(s,t,tag,key)
        del camera
    records=[]
    for tag in tags:
        key=prefix(s,t,tag)
        assert len(masks[tag])==nalt
        p=DEST/(key+'.npz')
        temp=io.BytesIO();np.savez_compressed(temp,**masks[tag])
        save(p,temp.getvalue(),True)
        with np.load(p)as z:
            assert set(z.files)==set(masks[tag])
            assert all(np.array_equal(z[k],masks[tag][k]) for k in z.files)
        records.append(dict(scene=s,teacher=t,method=tag,geometry=geom,sha=sha(p.read_bytes()),queries=nalt,
            checked_area=nalt,checked_paired_bytes=nalt if tag in old else 0,ply_sha=data['ply_sha'],
            decoder_sha=sha(npout(s,t,tag,'blind').read_bytes())))
    print(s,t,geom,nalt*len(tags),round(time.monotonic()-started,2),'s',round(torch.cuda.max_memory_reserved()/2**20),'MiB',flush=True)
    return records
def run(part):
    cfg=verify()
    assert set(cfg['geometry'].values())=={'U14','U16'}
    DEST.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    driver=setup_device();cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(960*2**20/torch.cuda.get_device_properties(0).total_memory)
    logs=[]
    for s in SCENES:
        for t in TEACHERS[part::2]:
            for geom in ('U16','U14'):
                fields=[k for k,v in cfg['geometry'].items() if v==geom]
                logs+=render_one(s,t,geom,fields)
                gc.collect();torch.cuda.empty_cache()
    assert len(logs)==304 and sum(x['queries']for x in logs)==10070
    savecsv(OUTDIR/f'alternate{part}.csv',logs,True)
def check():
    rows=read(OUTDIR/'alternate0.csv')+read(OUTDIR/'alternate1.csv')
    assert len(rows)==608 and sum(int(x['queries'])for x in rows)==20140
    assert sum(int(x['checked_area'])for x in rows)==20140 and sum(int(x['checked_paired_bytes'])for x in rows)==2120
    cfg=verify();assert len({(r['scene'],r['teacher'],r['method'])for r in rows})==608
    for r in rows:
        assert r['geometry']==cfg['geometry'][r['method']]
        assert sha((DEST/(prefix(r['scene'],r['teacher'],r['method'])+'.npz')).read_bytes())==r['sha']
    print('608 fields, 20140 alternate camera masks, 20140 area checks and 2120 paired byte matches')
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:run(int(sys.argv[1]))
