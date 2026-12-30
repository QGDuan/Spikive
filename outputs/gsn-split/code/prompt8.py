"""Blind uniform point prompts on training RGB only. Both teachers use the
same grid in the frame with longest side 1024. SAM2 coordinates are mapped
to its square image input and logits resampled to SAM1's cropped grid.
The three candidate logits are ranked by their own predicted IoU. No test
prompts, test cameras, GT annotations or old propagation edges are used.
Use from outputs/gsn-split with the training grids and rays already prepared.

    source code/env8.sh
    "$py" code/prompt8.py masks
    "$py" code/prompt8.py sam1
    "$py" code/prompt8.py sam2
    "$py" code/prompt8.py audit

SAM1 reads only work/interactive/lab/{scene}/grid{view}.npz, never the direct
prompt caches. SAM2.1 Large recomputes the regular grid directly from image
dimensions, sends each positive point separately through the official prompt
encoder and decoder, and saves all three quality estimates and the winning
index. The native8 geometry graph, same-group cycle and one-tick integration
window are independently regenerated for both dictionaries. The final audit
compares SAM1 winner IDs to the old V6 table after fitting. That comparison
is read-only and has no effect on graph weights, points or training targets.
"""
import io,json,struct,sys,threading,time,zipfile,zlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import native8
from native8 import ROOT,TMP,plan,sha,V6,V5
from table6 import write,read
STORE=TMP/'prompt'
SOURCE=ROOT.parents[1]/'work/interactive/lab'
TEACHERS=('sam1','sam2')
def grid(h,w):
    wh=(1024,int(h*1024/w+.5))
    pts=np.stack(np.meshgrid(np.arange(16,wh[0],32),np.arange(16,wh[1],32)),axis=-1).reshape(-1,2).astype('f4')
    return wh,pts

def generate():
    import torch
    from torch.nn.functional import interpolate
    from sam_family import SAM2
    from input5_geometry import workspace
    from PIL import Image
    torch.cuda.set_per_process_memory_fraction((5800*2**20)/torch.cuda.get_device_properties(0).total_memory)
    teacher=SAM2('cuda')
    p=teacher.predictor;m=teacher.model
    assert 'hiera_large' in teacher.checkpoint
    old={(r['scene'],int(r['view'])):r['source']for r in read(ROOT/'metrics/extract8_sam2.csv') if r['layer']=='native'}
    assert len(old)==120
    rows=[]
    with torch.inference_mode():
        for sc,d in plan.items():
            folder=STORE/'sam2'/'grid'/sc;folder.mkdir(exist_ok=True,parents=True)
            for v in d['train']:
                assert v not in d['test']
                dest=folder/f'{v}.npz'
                if not dest.exists():
                    start=time.perf_counter()
                    src=workspace(sc)/'images_undistorted'/d['files'][str(v)]
                    with Image.open(src)as f:rgb=np.array(f.convert('RGB'))
                    assert sha(rgb)==old[sc,v]
                    H,W=rgb.shape[:2]
                    (w,h),pts=grid(H,W)
                    p.set_image(rgb)
                    x=torch.as_tensor(pts,device='cuda')*torch.tensor([1024/w,1024/h],device='cuda')
                    masks=[];quality=[];picks=[];logits=[]
                    for q in x.split(40):
                        se,de=m.sam_prompt_encoder(points=(q[:,None],torch.ones((len(q),1),device='cuda',dtype=torch.int)),boxes=None,masks=None)
                        lo,s,_,_=m.sam_mask_decoder(image_embeddings=p.get_image_embedding(),image_pe=m.sam_prompt_encoder.get_dense_pe(),
                              sparse_prompt_embeddings=se,dense_prompt_embeddings=de,multimask_output=True,
                              repeat_image=len(q)>1,high_res_features=p._features['high_res_feats'])
                        assert s.shape==(len(q),3)
                        ind=torch.arange(len(q),device='cuda');best=s.argmax(1)
                        chosen=lo[ind,best][:,None]
                        low=interpolate(chosen,size=(round(h/4),256),mode='bilinear',align_corners=False)
                        masks.append(low>0);quality.append(s[ind,best][:,None]);picks.append(best);logits.append(s)
                    p.reset_predictor()
                    packed=np.packbits(torch.cat(masks).cpu().numpy(),axis=-1)
                    peak=torch.cuda.max_memory_allocated()/2**20
                    with dest.with_suffix('.tmp').open('wb')as f:
                        np.savez_compressed(f,pts=pts,dims=[H,W],size=[h,w],quality=torch.cat(quality).cpu().numpy(),masks=packed,
                            score=torch.cat(logits).cpu().numpy(),chosen=torch.cat(picks).cpu().numpy(),seconds=time.perf_counter()-start,
                            peak=peak,source=sha(rgb))
                    dest.with_suffix('.tmp').replace(dest)
                    del masks,quality,logits,chosen,low,se,de,lo
                with np.load(dest)as dct:
                    score=dct['score'];q=dct['quality'];chosen=dct['chosen']
                    assert np.isfinite(score).all() and np.array_equal(chosen,score.argmax(1)) and np.array_equal(q[:,0],score.max(1))
                    assert sha(dct['pts'])==sha(grid(*dct['dims'])[1]) and old[sc,v]==dct['source'].item()
                    rows.append(dict(scene=sc,view=v,teacher='sam2',source=old[sc,v],masks=sha(dct['masks']),quality=sha(q),
                                prompts=len(q),mean_iou_head=float(q.mean()),peak_mib=float(dct['peak']),seconds=float(dct['seconds'])))
                    print(sc,v,len(q),round(float(dct['seconds']),3),round(float(dct['peak'])),flush=True)
                write(ROOT/'metrics/prompt8_masks.csv',rows)
            (folder/'READY').write_text('15\n')
    assert len(rows)==120
    (STORE/'sam2/grid/READY').write_text('120\n')

def tokens(sc,teacher):
    from compile_tokens import table
    d=plan[sc]
    with np.load(TMP/f'rays/{sc}.npz')as data:
        xy,peak=data['xy'],data['peak']
        assert data['views'].tolist()==d['train']
    n=d['n'];buf=io.BytesIO();buf.write(struct.pack('<II',n,15))
    winners=np.zeros((15,n),'u2')
    views=[]
    for i,v in enumerate(d['train']):
        assert v not in d['test']
        src=SOURCE/sc/f'grid{v}.npz'if teacher=='sam1'else STORE/'sam2/grid'/sc/f'{v}.npz'
        with np.load(src)as data:a={k:data[k]for k in ('pts','quality','masks','dims','size')}
        (w,h),pts=grid(*a['dims'])
        assert np.array_equal(a['pts'],pts) and a['size'].tolist()==[h,w]
        assert a['masks'].shape==(len(pts),1,round(h/4),32)
        # The original token compiler filters broad masks covering >=75% of
        # pixels from the winner competition, ranks by predicted IoU minus
        # pixel distance / 30, and compresses all winning-mask memberships.
        c=np.where(peak[i]>.0005,peak[i]/.1,0.).clip(0.,1.)
        part=table(a,xy[i],c)
        rows,cols,width=struct.unpack_from('<III',part)
        assert len(part)==12+cols+rows*(width+2)+3*n
        keys=np.ndarray((rows,),'<u2',part,12+cols,(width+2,))
        ids=np.frombuffer(part,'<u2',n,len(part)-3*n)
        valid=np.frombuffer(part,'u1',n,len(part)-n)
        winners[i]=np.where(valid,keys[ids],0)
        assert winners[i].max()<cols and winners[i].max()>0
        views.append(dict(scene=sc,teacher=teacher,view=v,prompts=len(pts),prompt_hash=sha(pts),
                          selected=cols-1,rows=rows,assigned=int(np.count_nonzero(winners[i])),
                          masks=sha(a['masks']),quality=sha(a['quality']),confidence=sha(valid),table=sha(part)))
        buf.write(part)
    return buf.getvalue(),winners,views

def build(teacher):
    import torch
    torch.cuda.set_per_process_memory_fraction(880*2**20/torch.cuda.get_device_properties(0).total_memory)
    assert teacher in TEACHERS
    dst=STORE/teacher;dst.mkdir(exist_ok=True,parents=True)
    rows=[];evidence=[]
    for sc in plan:
        if teacher=='sam2':
            for _ in range(1200):
                if (dst/f'grid/{sc}/READY').exists():break
                time.sleep(1)
            else:raise TimeoutError(sc)
        t=time.monotonic()
        pts=native8.xyz(sc)
        buf,winners,stats=tokens(sc,teacher)
        g,r=native8.graph(pts,winners)
        rec=dict(scene=sc,teacher=teacher,n=len(pts),xyz=sha(pts),dictionary=sha(buf),local=sha(g),remote=sha(r),
                 local_edges=int(g[1]),remote_edges=int(r[1]),bytes=len(buf)+g.nbytes+r.nbytes,
                 prompts=sum(x['prompts']for x in stats),retained=sum(x['selected']for x in stats),
                 assigned=int(np.count_nonzero(winners)),seconds=round(time.monotonic()-t,3),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
        for k,val in [('table',buf),('local',g),('relay',r)]:
            path=dst/f'{sc}.{k}'
            tmp=dst/f'{sc}.{k}.tmp'
            with tmp.open('wb')as fd:fd.write(val)
            tmp.replace(path)
        (dst/f'{sc}.part').write_text(json.dumps(rec,indent=2))
        (dst/f'{sc}.part').replace(dst/f'{sc}.ready')
        rows.append(rec);evidence+=stats
        write(ROOT/f'metrics/prompt8_{teacher}.csv',rows)
        write(ROOT/f'metrics/prompt8_{teacher}_views.csv',evidence)
        print(sc,teacher,rec['retained'],rec['assigned'],rec['seconds'],rec['peak_mib'],flush=True)
        del buf,winners,g,r
    assert len(rows)==8 and len(evidence)==120
    (dst/'READY').write_text('8\n')

def decoder(sc,name,threads=4):
    """Return an unbound, clean Decoder. Assign the teacher's own frozen bank
    using probe7.rebind and bind the freshly trained gate before clicking.
    No load_aligned, old graph, label, old receptor or old feature is read.
    """
    import joint6 as j,scale5
    from scale_relative import ScaleRelative
    if name not in TEACHERS or not 1<=threads<=16:raise ValueError((name,threads))
    dst=STORE/name
    receipt=json.loads((dst/f'{sc}.ready').read_text())
    n=plan[sc]['n']
    assert (receipt['scene'],receipt['teacher'],receipt['n'])==(sc,name,n)
    b=(dst/f'{sc}.table').read_bytes()
    g=np.memmap(dst/f'{sc}.local',mode='r',dtype='<u4')
    r=np.memmap(dst/f'{sc}.relay',mode='r',dtype='<u4')
    assert sha(b)==receipt['dictionary'] and sha(g)==receipt['local'] and sha(r)==receipt['remote']
    assert int(g[0])==int(r[0])==n and len(g)==n+3+int(g[1]) and len(r)==n+3+int(r[1])
    assert struct.unpack_from('<II',b)==(n,15)
    z=j.Decoder.__new__(j.Decoder);z.sc=sc;z.n=n;z.threads=threads;z.lock=threading.Lock()
    z.ptr=None;z.base=None;z.trace=[];z.params={}
    with np.load(V6/f'models/surface_{sc}.npz')as data:z.surface=data['surface']
    evidence=json.loads((V6/f'models/surface_{sc}.json').read_text())
    assert sha(z.surface)==evidence['surface'] and evidence['views']==plan[sc]['train']
    z.out=np.empty((threads,n),'i4');z.counts=np.empty((threads,n+1,2),'u4')
    model=np.empty((3,n),'u1');model[0]=1;model[1:]=50
    p=SimpleNamespace(n=n,buf=b,graph=g,remote=r,model=model)
    p.d=SimpleNamespace(**vars(p))
    s=ScaleRelative.__new__(ScaleRelative)
    s.sc=sc;s.n=n;s.k=15;s.d=p.d;s.native=scale5._native()
    s.window=model[0];s.cut=model[2];s.view_indices=np.arange(15)
    s.row=g[2:3+n];s.edges=g[3+n:]
    s.winner=np.empty((15,n),'u2');s.c=np.empty((15,n),'u1')
    s.offset=np.empty(15,'i4')
    total=0;quality=[];off=8
    for v in range(15):
        h,w,l=struct.unpack_from('<III',b,off);off+=12
        assert 1<=h<65536 and 1<w<65536 and l==(w+6)//8
        s.offset[v]=total;total+=w
        quality.append(np.frombuffer(b,'u1',w,off));off+=w
        keys=np.ndarray((h,),'<u2',b,off,(l+2,));off+=h*(l+2)
        loc=np.frombuffer(b,'<u2',n,off);off+=2*n
        s.winner[v]=keys[loc]
        s.c[v]=np.frombuffer(b,'u1',n,off);off+=n
        assert keys.max()<w
    assert off==len(b)
    s.quality=np.concatenate(quality).astype('f8')/255.
    dummy=np.zeros(n,'f4');mass=np.zeros((total,2),'f4')
    s.native.pool5(b,dummy.ctypes.data,1,mass.ctypes.data)
    s.mass=mass[:,1].astype('f8')
    assert np.isfinite(s.mass).all() and not s.mass[s.offset].any()
    assert s.views[-1][-1]==len(b)
    z.p=p;z.f=s;z.prompt_teacher=name
    return z

def audit():
    from native8_check import validate_graph
    refs={}
    for teacher in TEACHERS:
        for _ in range(900):
            if (STORE/teacher/'READY').exists():break
            time.sleep(1)
        else:raise TimeoutError(teacher)
        refs[teacher]=read(ROOT/f'metrics/prompt8_{teacher}_views.csv')
        assert len(refs[teacher])==120
    summaries=[]
    for sc,info in plan.items():
        # Compare against old SAM1 dictionary for reporting only. Nothing from
        # this readback is used as a teacher or written into either model.
        with zipfile.ZipFile(V5/f'checkpoints/relief/{sc}.zip')as z:
            b=zlib.decompress(z.read('samples/5500/tokens.bin'))
        rec=dict(scene=sc,n=info['n'])
        n=info['n'];off=8
        assert struct.unpack_from('<II',b)==(n,15)
        previous=[];oldc=[]
        for v in range(15):
            rows,cols,width=struct.unpack_from('<III',b,off);off+=12+cols
            keys=np.ndarray((rows,),'<u2',b,off,(width+2,));off+=rows*(width+2)
            loc=np.frombuffer(b,'<u2',n,off);off+=2*n
            previous.append(keys[loc]);oldc.append(np.frombuffer(b,'u1',n,off));off+=n
        assert off==len(b)
        for teacher in TEACHERS:
            z=decoder(sc,teacher,1)
            low,high,strong=validate_graph(z.p.remote,n)
            assert validate_graph(z.p.graph,n)[:2]==(12,12)
            rec[teacher+'_valid']=int(((z.f.c>0)&(z.f.winner>0)).sum())
            rec[teacher+'_positive_quality']=int((z.f.quality>0).sum())
            rec[teacher+'_strong']=strong
            for i,(loc,bits,_)in enumerate(z.f.views):
                chosen=z.f.winner[i].astype('i4')-1
                ok=(chosen>=0)&(z.f.c[i]>0)
                assert np.all((bits[loc[ok],chosen[ok]>>3]>>(7-(chosen[ok]&7)))&1)
            if teacher=='sam1':
                c=z.f.c.copy()
                rec['v6_sam1_old_visible_winner_diff']=int(((np.asarray(previous)!=z.f.winner)&(c>0)).sum())
                rec['v6_sam1_conf_diff']=int((np.asarray(oldc)!=c).sum())
                rec['v6_max_conf_delta']=int(np.abs(np.asarray(oldc).astype('i4')-c).max())
            else:assert np.array_equal(c,z.f.c)
            del z
        assert rec['v6_max_conf_delta']<=1
        summaries.append(rec);print(rec,flush=True)
    for a,b in zip(refs['sam1'],refs['sam2']):
        assert all(a[k]==b[k]for k in ('scene','view','prompt_hash','prompts','confidence'))
    probes=sum(int(r['prompts']) for r in refs['sam2'])
    assert len(list((STORE/'sam2/grid').glob('*/*.npz')))==120
    write(ROOT/'metrics/prompt8_check.csv',summaries)
    (STORE/'READY').write_text(json.dumps(dict(teachers=2,scenes=8,training_frames=120,prompts_per_teacher=probes)))

if __name__=='__main__':
    if sys.argv[1]=='masks':generate()
    elif sys.argv[1]in TEACHERS:build(sys.argv[1])
    elif sys.argv[1]=='audit':audit()
    else:raise ValueError('masks | sam1 | sam2 | audit')
