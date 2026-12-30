from replay import *
from summarize import records

def replay(s,t,queries):
    tag=s+'_'+t;root=X/'models/native'
    m=read(P/s/(t+'.json'));n=m['n']
    x=np.memmap(P/s/(t+'.ply'),dtype='<f4',mode='r',offset=m['header'],shape=(n,110))
    f=x[:,61:93].copy();xyz=x[:,:3].copy()
    adj,info,gate,end,c0,W0=network(root,s,t,n,f,xyz,True)
    with np.load(X/'models/own'/(tag+'.npz')) as z:code=z['codes'];W=z['F25']
    gate=read(X/'models/receiver'/(tag+'.json'))
    assert gate['feature']==sha(f) and gate['W']==sha(W) and gate['codes']==sha(code)
    arrays=dict(x=xyz,f=f,codes=code,W=W,adj=adj,cohort=np.zeros(n,'u1'))
    core=X/'ref24/code/core.cjs'
    cfg=dict(n=n,tag=tag,arm='F25',w=gate['w'],terminal=end['sphere'],core=str(core),
        core_sha=sha(core.read_bytes()),countercheck=queries)
    with tempfile.TemporaryDirectory(dir=D/'work') as tmp:
        tmp=Path(tmp);cfg['sha']={k:sha(v) for k,v in arrays.items()}
        for k,a in arrays.items():a.tofile(tmp/k)
        store(tmp/'job.json',cfg)
        subprocess.run(['node',str(D/'code/replay.cjs'),str(tmp)],check=True,cwd=D)
        return read(tmp/'out.json')

def sweep():
    for native in (False,True):
        pairs,metrics=layout(native)
        for r in records('F25',native):
            for x in r['anchored']:
                if x['fired']:continue
                tag=r['tag'];j=x['j']
                c=np.load(X/'models/own'/(tag+'.npz'))['codes']
                pool=c==c[j]
                pool[[a[0] for a in read(pairs/(tag+'.json'))]]=False
                seeds=np.flatnonzero(pool)
                assert x['seed'] in seeds and j not in seeds
                queries=[dict(q=i,seed=int(a),target=j) for i,a in enumerate(seeds)]
                out=replay(r['scene'],r['teacher'],queries)
                hits=[a for a in out if a['response']['active']]
                print(native,tag,j,len(seeds),len(hits), hits[0] if hits else None,flush=True)
                store(metrics/'F25'/('witness_'+tag+'_'+str(j)+'.json'),out)
if __name__=='__main__':sweep()
