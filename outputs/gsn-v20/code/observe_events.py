"""Cross-camera targets for causal training trajectories; the teacher is never switched."""
from sweep import *
from scipy.sparse import csr_matrix
def responses(st):
    sc,t=st;tag=job(sc,t); tic=time.monotonic()
    m=HERE/f'metrics/fits/{tag}.stim.json'
    d=F/f'record/{tag}.npz'
    if d.exists():return
    a=json.loads(m.read_bytes())
    r=np.fromfile(F/f'record/{tag}.bin','f').reshape(-1,22)
    assert sha(r)==a['trace']
    seed=np.array(a['train'])
    i=r[:,20].astype(int); j=r[:,1].astype(int)
    assert (seed[i]==r[:,0]).all()
    with np.load(X/f'compact/spread/{tag}.npz')as src:
        codes=src['codes']; gain=src['gain'].reshape(2048,2048)
    assert sha(codes)==a['codes']
    g=gain[codes[seed]].astype('f')/255
    ns=len(seed)
    top,bot=np.zeros((2,len(r)),float)
    sq=np.zeros(len(r),float)
    checks=meta(HERE/f'train/checks/{tag}')
    with np.load(trdir(tag))as h:
        for v in range(15):
            # Compare this seed's frozen synapse profile with same-teacher groups
            # observed from the current camera. Ignore missing rays.
            resp=h['a'+str(v)]; mass=h['m'+str(v)]
            assert sha(resp)==checks['train'][v]['response'] and sha(mass)==checks['train'][v]['mass']
            resp=resp.astype('f')/255
            conf=h[f's{v}']
            pix=h[f'pos{v}']; vis=h[f'vis{v}'].astype('f')/255
            book=np.unpackbits(h[f'bits{v}'],axis=1,count=len(conf))
            # True at the source pixel, weighted by self quality and agreement.
            qa=book[pix[seed]]*conf
            match=((g*mass)@resp)**2/np.maximum(((g*g)@mass)[:,None]*((resp*resp).T@mass)[None,:],1e-9)
            score=qa*match
            prob=score/np.maximum(score.sum(1,keepdims=True),1.e-12)
            support=np.sqrt(np.minimum(1,score.sum(1)/np.maximum(qa.sum(1),1e-12)))
            # Restrict to unique requested receivers for the given group of seeds.
            p=csr_matrix(prob)@np.ascontiguousarray(book.T,dtype='f')
            val=np.clip(p[i,pix[j]],0,1)
            w=support[i]*vis[seed[i]]*vis[j]
            top+=w*val; bot+=w; sq+=w*val*val
    target=top/bot.clip(1e-12)
    var=np.maximum(0,sq/bot.clip(1e-12)-target**2)
    assert (target>=0).all()and(target<=1.000001).all()
    # Silence trials measure b alone. They do not receive click membership labels.
    valid=(bot>0)&(r[:,21]!=0)
    pack=dict(y=target.clip(0,1).astype('f'),n=bot.astype('f'),var=var.astype('f'),addr=codes[j])
    proof=dict(scene=sc,teacher=t,valid=int(valid.sum()),unique=int(len(np.unique(j[valid]))),
               y=float(target[valid].mean()),vote_sd=float(np.sqrt(var[valid].mean())),
               units=float(bot[valid].mean()),inputs=sha(trdir(tag).read_bytes()),
               stats={k:sha(v)for k,v in pack.items()})
    with d.with_suffix('.part').open('wb')as f:np.savez(f,**pack)
    (HERE/f'metrics/fits/{tag}.obs.json').write_text(json.dumps(proof,indent=1))
    d.with_suffix('.part').replace(d)
    print(tag,proof['valid'],round(proof['y'],3),round(proof['units'],2),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(5)as pool:
        list(pool.map(responses,[(s,t)for s in SCENES for t in FIELDS]))

