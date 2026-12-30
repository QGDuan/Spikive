from common import *
from hierarchy import Bank
import time,os,random,hashlib,gc
from blocking_wait import setup
def setup_device():
    driver,state=setup()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.empty(1,device='cuda')
    assert state()[0]&7==4
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return driver
def timer(fn):
    t=time.perf_counter_ns();c=time.process_time_ns()
    a=fn()
    cpu=time.process_time_ns()-c; wall=time.perf_counter_ns()-t
    return a,(wall/1e6,cpu/1e6,100*cpu/wall)
def save_mask(path,mask):
    cv2.imwrite(str(path),np.where(mask,255,0).astype('u1'),[cv2.IMWRITE_PNG_BILEVEL,1,cv2.IMWRITE_PNG_COMPRESSION,4])
def encode(sam,im):
    from libs.segment_anything.utils.transforms import ResizeLongestSide
    tr=ResizeLongestSide(sam.image_encoder.img_size)
    def work():
        frame=tr.apply_image(im)
        a=torch.as_tensor(frame,device='cuda').permute(2,0,1).contiguous()
        e=sam.image_encoder(sam.preprocess(a)[None])
        torch.cuda.synchronize()
        return e,frame.shape[:2]
    work()
    times=[]
    for _ in range(3):
        (e,shape),t=timer(work);times.append(t)
    def ask(x,y):
        pt=tr.apply_coords(np.array([[x,y]],np.float32),im.shape[:2])
        point=torch.as_tensor(pt,dtype=torch.float,device='cuda')[None],torch.ones((1,1),device='cuda',dtype=torch.int)
        sparse,dense=sam.prompt_encoder(points=point,boxes=None,masks=None)
        lo,score=sam.mask_decoder(image_embeddings=e,image_pe=sam.prompt_encoder.get_dense_pe(),sparse_prompt_embeddings=sparse,dense_prompt_embeddings=dense,multimask_output=True)
        out=sam.postprocess_masks(lo,shape,im.shape[:2])[0]>sam.mask_threshold
        return out.index_select(0,score.argmax(1))[0].cpu().numpy()
    return ask,np.median(times,0).tolist()
def evaluate(r,sam,meta,repeats=7):
    name=r.name;src,dst=PAIRS[name]
    out=ROOT/'figures'/name;out.mkdir(exist_ok=True)
    ren=Renderer(r)
    im=getimage(r,src);pick=np.load(r/'obs'/f'pick{src}.npz')['ids']
    assert im.shape[:2]==pick.shape
    cv2.imwrite(str(out/'photo.jpg'),im[:,:,::-1],[1,96])
    engines={p.stem:engine(p) for p in sorted((r/'models').glob('*.npz'))}
    bank=Bank(r/'bank.npz')
    ask,enc=encode(sam,im)
    ma=json.loads((r/'meta.json').read_text())
    assert not set(ma['train'])&set([src,dst])
    assert not set(bank.views)&set([src,dst])
    meta[name]=dict(encode=enc,width=im.shape[1],height=im.shape[0],n=len(ren.rgb),groups=len(bank.ids),train=ma['train'],pair=[src,dst],stats=json.loads((r/'models/ablate.json').read_text()))
    methods=['sam','bank',*engines]
    def query(k,x,y):
        if k=='sam':return ask(x,y),-1,-1,-1,-1,0
        s=int(pick[y,x])
        start=time.perf_counter_ns()
        if s<0:ids,w,reads=np.array([],np.int32),[],0
        elif k=='bank':
            best=bank.query(s)[1]
            ids,w,reads=(bank.ids[best] if best is not None else np.array([],np.int32)),[],-1
        else:ids,w,reads=engines[k].click(s)
        dt=(time.perf_counter_ns()-start)/1e3
        mask=ren.mask(src,ids)
        return mask,len(ids),len(w),int(reads),s,dt
    tests=list(entries(r))
    for _ in range(2):
        for k in methods:query(k,*tests[0][2][0])
    rows=[];raw=[]
    rng=random.Random(24)
    for test,gt,points in tests:
        i=test['idx'];save_mask(out/f'{i}_ref.png',gt)
        for j,(x,y) in enumerate(points):
            n=repeats if j==0 else 1
            perf={k:[] for k in methods};masks={}
            for rep in range(n):
                rng.shuffle(methods)
                for k in methods:
                    value,t=timer(lambda:query(k,x,y))
                    mask,num,hops,reads,s,us=value
                    if k not in masks:masks[k]=mask
                    perf[k].append((*t,us))
                    raw.append(dict(scene=name,idx=i,click=j,method=k,repeat=rep,ms=t[0],cpu_ms=t[1],cpu_pct=t[2],graph_us=us))
                    if rep==0:
                        if j==0:save_mask(out/f'{i}_{k}.png',mask)
                        rows.append(dict(**test,click=j,x=x,y=y,seed=s,method=k,selected=num,waves=hops,reads=reads,**score(mask,gt)))
            for row in rows[-len(methods):]:
                k=row['method']
                times=np.median(perf[k],0)
                row.update(ms=times[0],cpu_ms=times[1],cpu_pct=times[2],graph_us=times[3],sam_iou=iou(masks[k],masks['sam']))
        print(name,i,test['name'],'%.2f%%'%(100*test['area']),*(f"{z['method']}={z['iou']:.3f}" for z in rows[-len(methods)*5:][:len(methods)] if z['method'] in ['gsn','gsn_snn','knn','matched','bank','sam']))
    del engines,ren
    return rows,raw
@torch.no_grad()
def main(base,keys):
    driver=setup_device()
    from libs.segment_anything import build_sam_vit_h
    c=config(base/'scenes/truck/config.json')
    weight=c['project']/'libs/segment_anything/sam_vit_h_4b8939.pth'
    sam=build_sam_vit_h(str(weight)).cuda().eval().requires_grad_(False)
    meta=dict(hardware=dict(gpu=torch.cuda.get_device_name(),cpu=next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in x),logical=os.cpu_count(),torch=str(torch.__version__),repeats=7,wait='blocking',sam=weight.name,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    a=[];b=[]
    for k in keys or PAIRS:
        x,y=evaluate(base/'scenes'/k,sam,meta);a+=x;b+=y
        csvsave('clicks.csv',a);csvsave('times.csv',b)
        (ROOT/'metrics/machine.json').write_text(json.dumps(meta,indent=2))
        gc.collect()
    print('TESTS OK',len(a))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2:])
