"""Replay each observation once on a fixed snapshot and verify online/offline identities."""
from common import *
from analysis import read
from ablate import adapt
import hashlib
def run(base):
    r=base/'scenes/truck'
    ev=Evidence(r/'data','ray');pre,dst=ev.pre,ev.net.dst
    theta=adapt(ev,ev.score('votes'))
    obs=dict(np.load(r/'data/observations.npz'))
    p=np.zeros(len(dst),'f4');q=p.copy();a=p.copy()
    edges=[]
    for i in [87299,3246,22789,90526,6408,2667,7063]:
        jj=np.flatnonzero((pre==i)&(dst==(53760 if i in [87299,3246,22789,90526] else 4666)))
        if jj.size:edges.append(int(jj[0]))
    hist=[];stage=[];prev=np.zeros(len(dst),bool)
    for t,(view,l,cf) in enumerate(zip(obs['views'],obs['labels'],obs['conf'])):
        w=np.minimum(cf[pre],cf[dst])
        x,y=l[pre],l[dst];named=(x>0)&(y>0)
        p+=w*((x==y)&named)
        q+=w*((x!=y)&named)
        a+=w*((x!=y)&~named)
        score=(p+.25*ev.q)/(1+p+q+.5*a)
        neg=q+.5*a;total=p+neg
        def agg(m):return np.bincount(dst,weights=m,minlength=len(theta))
        b=.75+.13*((1+agg(neg/(total+1)))/(4+agg(total/(total+1))))
        strong=score>=.75
        stage.append(dict(t=t+1,view=int(view),weak=int(((score>=.55)&~strong).sum()),strong=int(strong.sum()),added=int((~prev&strong).sum()),removed=int((prev&~strong).sum()),theta=float(b[53760])))
        prev=strong
        for j in edges:
            s=float(score[j])
            hist.append(dict(t=t+1,view=int(view),pre=int(pre[j]),dst=int(dst[j]),pos=float(p[j]),neg=float(neg[j]),cos=float(ev.ff[j]),p=s,W=s+.14 if s>=.75 else .375+.625*(s-.55) if s>=.55 else 0,B=-float(b[dst[j]])))
    err=np.max(np.abs(ev.score('votes')-score));errb=np.max(np.abs(theta-b))
    print('stream',err,errb,stage[-1],len(edges))
    assert err<1e-5 and errb<1e-5
    csvsave('stream_synapses.csv',hist);csvsave('stream_edges.csv',stage)
    history=list(map(json.loads,(ROOT/'metrics/joint_history.jsonl').read_text().splitlines()))
    assert all(row['teacher_grad']==False for row in history)
    models=[]
    for key in [*PAIRS,'scan97','scan24']:
        r=base/'scenes'/key
        z=dict(np.load(ROOT/f'models/{key}.npz'))
        n=len(z['xyz'])
        xyz=np.load(r/'obs/scene.npz')
        assert np.array_equal(xyz['xyz'],z['xyz'])
        deg=np.diff(z['pulse_row'])
        main=z['pulse_W'];B=z['pulse_Bn']
        assert B.max()<-.75+1e-6 and B.min()>=-.880001 and deg.max()<=12
        ct=(main<.55).sum()
        models.append(dict(scene=key,N=n,OR=len(z['gsn_dst']),checked=len(z['gsn_check_dst']),snn=len(main),weak=int(ct),biases=int(len(np.unique(B))),or_bytes=z['gsn_row'].nbytes+z['gsn_dst'].nbytes,pulse_bytes=sum(z['pulse_'+k].nbytes for k in ['row','dst','W','Bn']),bank_bytes=sum(z[k].nbytes for k in ('bank_ptr','bank_ids','bank_stats')),frozen_sha256=hashlib.sha256(xyz['f'].tobytes()).hexdigest()))
    csvsave('storage.csv',models)
    tables=dict(history=history,storage=models,stream=stage,edges=hist,err=float(err),errb=float(errb),previous=read('previous'),size_limit=read('size_limit') if (ROOT/'metrics/size_limit.csv').is_file() else [])
    (ROOT/'metrics/stream.js').write_text('window.AUDIT='+json.dumps(tables,separators=(',',':'),ensure_ascii=False)+';')
if __name__=='__main__':run(Path(sys.argv[1]))
