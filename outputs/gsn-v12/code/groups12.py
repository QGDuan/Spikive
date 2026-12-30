"""Train-only self coactivation cues. Projection takes only training camera positions.
The high-resolution SAM ablation uses its matching *frozen* prompt decoder operated on a blind uniform grid.
The common spatial variant is obtained by merging visible points using their own feature field.
"""
from spatial12 import *
def prompt(path):
    with np.load(path)as z:
        x,y=z['xy'].T
        raw=np.unpackbits(z['signal'],axis=-1)[:,:,:int(z['w'])]
        _,h,w=raw.shape
        q=z['quality']
        H,W=z['shape']
    # Unify repeated positive prompts for the same surface by soft overlap,
    # attribute only the seed-side competition. Never use test coordinates.
    yy,xx=np.mgrid[:h,:w];valid=raw.mean((1,2))
    IDs=np.arange(len(q))
    seedx=x.astype(int).clip(0,w-1);seedy=y.astype(int).clip(0,h-1)
    valid=(valid>0)&(valid<.75)&(raw[IDs,seedy,seedx]>0)
    # Random-free co-response: every stimulus is evaluated at the entire input grid.
    response=raw[:,seedy,seedx].astype('f4')
    gram=response@response.T
    area=gram.diagonal()
    dice=2*gram/np.maximum(area[None]+area[:,None],1)
    # Stable location likelihood inside each positively responding region.
    best=np.full((h,w),-np.inf,'f4');winner=np.zeros((h,w),'i4')
    hist=[]
    for idx in np.argsort(-q):
        if not valid[idx]:continue
        mask=raw[idx].view(bool)
        s=q[idx]-np.sqrt((xx+.5-x[idx])**2+(yy+.5-y[idx])**2)/32
        ok=(s>best)&mask
        winner[ok]=idx+1;best[ok]=s[ok]
        hist.append(idx)
    owners=np.arange(len(q)+1);anchors=[]
    for j in hist:
        good=(dice[j,anchors]>.75)
        if good.any():owners[j+1]=1+anchors[np.argmax(dice[j,anchors])]
        else:anchors.append(j)
    return owners[winner],H,W
def run(arg):
    sc,t,kind=arg
    out=R/kind/f'{sc}_{t}.npz';out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():return
    with np.load(R/f'eval/rays/{sc}.npz')as z:
        xy,peak,views=z['xy'],z['peak'],z['views'].tolist()
    assert views==plan[sc]['train'] and set(views).isdisjoint(plan[sc]['test'])
    samples=[]
    for iv,v in enumerate(views):
        if kind=='native' and t.startswith('sam'):
            path=R/f'stim/{t}/{sc}/{v}.npz'
            for _ in range(1200):
                if path.is_file():break
                time.sleep(.5)
            seg,H,W=prompt(path)
        else:
            with np.load(T/sc/f'{v}.npz')as z:
                H,W=z['shape'];a=z['xy']
                c=z[t];life=z[t+'_life'];score=life[c]
                win=np.argmax(score[1:-1],0)+1
                if kind=='fine':win=np.argmax(score[:4],0)
                if kind=='k64':win=np.full(len(win),2,dtype='i4')
                seg=c[win,np.arange(len(win))][a]+1
        h,w=seg.shape
        x,y=xy[iv].astype('f4').T
        values=seg[np.minimum(h-1,(y*h/H).astype(int)),np.minimum(w-1,(x*w/W).astype(int))]
        samples.append(np.where(peak[iv]>.0005,values,0))
    code=np.stack(samples).astype('<u2')
    with out.with_suffix('.part').open('wb')as stream:np.savez(stream,code=code)
    out.with_suffix('.part').replace(out)
    print(sc,t,kind,sha(code),round((code>0).sum(0).mean(),2),flush=True)
if __name__=='__main__':
    jobs=[(sc,t,sys.argv[1])for t in sys.argv[2:] or ['sam1','sam2','dinov3','radio'] for sc in plan]
    with ProcessPoolExecutor(max_workers=5)as pool:list(pool.map(run,jobs))
