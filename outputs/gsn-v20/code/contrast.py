"""Estimate excess co-response relative to the corresponding address in each camera."""
from sweep import *

def contrast(st):
    sc,t=st;tag=job(sc,t)
    stim=json.loads((HERE/f'metrics/fits/{tag}.stim.json').read_bytes())
    obs=json.loads((HERE/f'metrics/fits/{tag}.obs.json').read_bytes())
    src=F/f'record/{tag}'
    r=np.fromfile(src.with_suffix('.bin'),'f').reshape(-1,22)
    with np.load(src.with_suffix('.npz'))as f:
        addr=f['addr']; n=f['n']; y=f['y']
    assert sha(r)==stim['trace'] and sha(addr)==obs['stats']['addr']
    seed=np.array(stim['train'])
    i=r[:,20].astype(int);j=r[:,1].astype(int)
    with np.load(X/f'compact/spread/{tag}.npz')as u:
        codes=u['codes'];g=u['gain'].reshape(K,K)[codes[seed]].astype('f')/255
    assert sha(codes)==stim['codes']
    top=np.zeros(len(i),'d');den=top.copy()
    with np.load(trdir(tag))as h:
        for v in range(15):
            resp=h[f'a{v}'].astype('f')/255
            pix=h[f'pos{v}'];vis=h[f'vis{v}'].astype('f')/255
            mass=h[f'm{v}'];conf=h[f's{v}']
            book=np.unpackbits(h[f'bits{v}'][pix[seed]],axis=1,count=len(conf))
            qa=book*conf
            match=((g*mass)@resp)**2/np.maximum(((g*g)@mass)[:,None]*((resp*resp).T@mass)[None,:],1e-9)
            score=qa*match
            prob=score/np.maximum(score.sum(1,keepdims=True),1.e-12)
            support=np.sqrt(np.minimum(1,score.sum(1)/np.maximum(qa.sum(1),1e-12)))
            expected=np.clip(prob@resp.T,0,1)
            w=support[i]*vis[seed[i]]*vis[j]
            top+=w*expected[i,addr];den+=w
    assert np.allclose(n,den)
    avg=top/den.clip(1e-12)
    np.save(src.with_suffix('.npy'),avg.astype('f'))
    print(tag,float((y-avg).mean()),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(5)as pool:
        list(pool.map(contrast,[(s,t)for s in SCENES for t in FIELDS]))
