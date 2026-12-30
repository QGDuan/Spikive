"""Exploratory exchangeable camera-pair training. Never load an evaluation reference."""
from fit import *
from scipy.sparse import csr_matrix
from scipy.special import logit
from seal import check
import datetime
J=HERE/'pair'
def votes(tag,d):
    obs=meta(HERE/f'metrics/fits/{tag}.obs.json')
    r=d['x']; i=d['cycle']; seed=np.array(meta(HERE/f'metrics/fits/{tag}.stim.json')['train'])
    j=r[:,1].astype(int);assert (seed[i]==r[:,0]).all()
    checks=meta(HERE/f'train/checks/{tag}')
    with np.load(X/f'compact/spread/{tag}.npz')as src:
        codes=src['codes']
        g=src['gain'].reshape(K,K)[codes[seed]].astype('f')/255
        assert np.array_equal(codes[j],d['addr'])
    yes,no,same,other=np.zeros((4,len(r)))
    assert sha(trdir(tag).read_bytes())==obs['inputs']
    with np.load(trdir(tag))as h:
        for v in range(15):
            resp=h[f'a{v}'];mass=h[f'm{v}'];pix=h[f'pos{v}']
            assert sha(resp)==checks['train'][v]['response']and sha(mass)==checks['train'][v]['mass']
            conf=h[f's{v}'];vis=h[f'vis{v}'].astype('f')/255
            book=np.unpackbits(h[f'bits{v}'],axis=1,count=len(conf))
            qa=book[pix[seed]]*conf
            resp=resp.astype('f')/255
            match=((g*mass)@resp)**2/np.maximum(((g*g)@mass)[:,None]*((resp*resp).T@mass)[None,:],1e-9)
            score=qa*match
            prob=score/np.maximum(score.sum(1,keepdims=True),1.e-12)
            support=np.sqrt(np.minimum(1,score.sum(1)/np.maximum(qa.sum(1),1e-12)))
            p=csr_matrix(prob)@np.ascontiguousarray(book.T,dtype='f')
            val=np.clip(p[i,pix[j]],0,1).astype('d')
            weight=(support[i]*vis[seed[i]]*vis[j]).astype('d')
            # Accumulate every distinct pair exactly once. No same-camera square.
            a=weight*val;b=weight*(1-val)
            same+=a*yes;other+=b*no
            yes+=a;no+=b
    n=yes+no
    assert np.allclose(yes/n.clip(1e-12),d['teacher'],atol=2.e-6)
    assert np.allclose(n,np.load(F/f'record/{tag}.npz')['n'])
    p=(same/(same+other).clip(1.e-30)).clip(1.e-4,1-1.e-4)
    c=2*(same+other)/(n*n).clip(1.e-30)
    assert c.min()>=0 and c.max()<=1
    c[d['pattern']==0]=0
    return p,c

def learn(st):
    tag=job(*st);d=sample(tag)
    p,c=votes(tag,d)
    l=logit(p);u=expit(d['raw'])
    mask=(d['pattern']==1)
    w=d['conf']*c*mask
    i=d['cycle']
    lo,hi=np.full(90,-25.),np.full(90,25.)
    for _ in range(26):
        mid=(hi+lo)/2
        z=np.bincount(i,w*(expit(l+mid[i])-u),minlength=90)>0
        hi=np.where(z,mid,hi);lo=np.where(z,lo,mid)
    d['y']=u+.5*c*(expit(l+((lo+hi)/2)[i])-u)
    param,stat=solve(d)
    stat.update(supported=int((c>0).sum()),sweeps=int(len(c)),agreement=float(c[mask].mean()),
                target_sha=sha(d['y']),evidence_sha=sha(c))
    row=dict(scene=st[0],teacher=st[1],stats=stat,params={'wbPair':param})
    f=J/f'models/{tag}.json'
    if f.exists():assert row==json.loads(f.read_bytes())
    else:f.write_text(json.dumps(row))
    print(tag,stat['supported'],round(stat['agreement'],4),round(stat['grad'],9),flush=True)

if __name__=='__main__':
    cfg=check()
    with ThreadPoolExecutor(5)as pool:
        list(pool.map(learn,[(s,t)for s in SCENES for t in FIELDS]))
    record=dict(stamp=datetime.datetime.now().astimezone().isoformat(),method=cfg['methods']['U20'].replace('Centered','Pair'),
      status='Post hoc mechanism experiment. Center each source on the U19 rate. Two different cameras must support the same membership or rejection, otherwise defer to the previous voltage. No test label in fit. No additional variants or tuning.',
      sha={os.path.relpath(p,J):sha(p.read_bytes())for p in [J/'learn.py',HERE/'metrics/lock.json',HERE/'large/metrics/lock.json',*sorted(J.glob('models/*.json'))]})
    f=J/'lock.json'
    if f.exists():assert json.loads(f.read_bytes())['sha']==record['sha']
    else:f.write_text(json.dumps(record,indent=1))

