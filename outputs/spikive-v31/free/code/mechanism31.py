"""Post-freeze mechanism analysis on identical historical rays. No model parameter or readout changes.
Condition on the event stream of V30Observed. Compare the actual V31 trace and the margin at the V30 event tick.
"""
from core31 import *
from observed import Observed
from collections import defaultdict
import model30,csv

def decompose(f,prev,seed):
    q=prev.one(seed,'V30')
    r=f.one(seed,'V31')
    dst=f.dst;n=f.n
    m=f.models['OnePass'];old=prev.models['Tied']
    ids=q['ids'];ticks=q['ticks'];tc=len(ids)
    # Compare each prefix at the time that V30 first attained its own threshold.
    loc=np.full(n,-1,'i4');loc[ids]=np.arange(tc)
    post=loc[dst[ids]].ravel()
    arc=np.flatnonzero(post>0);j=post[arc];i=arc//16
    lag=ticks[j]-ticks[i]-1
    ok=lag>=0
    i=i[ok];j=j[ok];lag=lag[ok];direction=arc[ok]%16
    a,c,z=f.ctx.inputs(seed)
    sim=cpu(a);c=float(c);z=float(z)
    z0=prev.sd*q['scale_z']
    old_bias=old['b']+old['pair']*(sim-c)+old['context']*float(z0)
    new_bias=m['b']+m['pair']*(sim-c)+m['context']*z
    lo=old['G'];hi=m['G']
    W0=prev.weights['Tied'][ids[i],direction]
    W1=f.weights['OnePass'][ids[i],direction]
    amp0=cpu(t.sigmoid(old['emit']*a))[ids[i]]
    amp1=cpu(t.sigmoid(m['emit']*a))[ids[i]]
    def drive(w,rho):
        m=np.bincount(j,w*np.power(rho,lag),minlength=tc)
        return m/(1+m)
    f0=drive(W0*amp0,old['rho'])
    fw=drive(W1*amp1,old['rho'])
    f1=drive(W1*amp1,m['rho'])
    u0=old_bias[ids]+lo*f0
    u1=new_bias[ids]+hi*f1
    if tc>1:assert u0[1:].min()>-5.e-6,(f.s,seed,float(u0[1:].min()))
    delta={'offset':m['b']-old['b'],'slope':(m['pair']-old['pair'])*(sim[ids]-c),
           'scale':m['context']*z-old['context']*float(z0),
           'gain':(hi-lo)*f0,'synapse':hi*(fw-f0),'retention':hi*(f1-fw)}
    assert np.max(np.abs(sum(delta.values())-u1+u0))<4.e-6
    keep=np.zeros(n,bool);keep[r['ids']]=True
    lost=~keep[ids]
    assert not lost[0]
    lost_ids=ids[lost]
    missed=int(lost.sum())
    untouched=int((r['seen'][lost_ids]==0).sum())
    capped=int(r['block'][lost_ids].sum())
    weak=missed-untouched-capped
    assert weak>=0
    deficits=lost&(u1<0)
    fbits=cpu(f.e.f)
    trial=dict(seed=seed,before=tc,after=len(r['ids']),seen0=int(q['seen'].sum()),seen1=int(r['seen'].sum()),
               first0=int((ticks==1).sum()),first1=int((r['ticks']==1).sum()),
               overlap=tc-missed,gained=len(r['ids'])-tc+missed,lost=missed,untouched=untouched,capped=capped,weak=weak,
               no_common=int(((fbits[lost_ids]&fbits[seed])==0).sum()),impossible=int((new_bias[lost_ids]+hi<0).sum()),
               fail_at_prior_tick=int(deficits.sum()),would_pass_at_prior_tick=int((lost&(u1>=0)).sum()),
               prev_event_sha=sha(ids),event_sha=sha(r['ids']),
               old_margin=float(u0[lost].sum()),new_margin=float(u1[lost].sum()),
               context0=float(old['context']*float(z0)),context1=float(m['context']*z),
               support0=q['scale_z'],support1=r['scale_z'],rho0=old['rho'],rho1=m['rho'])
    for k,val in delta.items():
        x=np.broadcast_to(val,u1.shape)
        trial['delta_'+k]=float(x[lost].sum())
        trial['rescue_'+k]=int((deficits&((u1-x)>=0)).sum())
    # Substitute the complete old bias, or old synaptic transfer only, while keeping old arrivals fixed.
    for k,val in [('bias',old_bias[ids]+hi*f1),('drive',new_bias[ids]+lo*f0)]:
        trial['rescue_'+k]=int((deficits&(val>=0)).sum())
    return trial

@t.inference_mode()
def scene_rows(s):
    f=Field(s)
    # The archived V30 engine is fed identical geometry & frozen SAM2 tensor.
    model30.scene=lambda k: f.e if k==s else None
    prev=Observed(s);known={};replayed=[];diagnostic=[]
    for g in ('predictions','extra','reserve','new','new-extra','new-reserve','peak','peak-extra','peak-reserve'):
        p=U/f'metrics/{g}/{s}.json'
        if not p.exists():continue
        test=read(p)['events']
        original=[z for z in test if z['method']=='V30Observed']
        active=[z for z in test if z['method']=='V31']
        assert len(original)==len(active)
        with np.load(U/f'{g}/{s}.npz')as z:ref=z['V30Observed']
        for row,cur in zip(original,active):
            seed=row['seed']
            assert seed==cur['seed']
            if seed not in known:
                y=prev.one(seed,'V30')
                known[seed]=(sha(y['ids']),pack(y['ids'],prev.n))
            ordered,x=known[seed]
            replayed.append(dict(group=g,scene=s,seed=seed,q=row['q'],order_equal=ordered==row['sha'],
                             membership_equal=np.array_equal(x,ref[row['q']]),observed=row['observed']))
            if g in ('predictions','extra','reserve'):
                fields=decompose(f,prev,seed)
                assert fields['prev_event_sha']==row['sha'] and fields['event_sha']==cur['sha']
                diagnostic.append(dict(group=g,scene=s,q=row['q'],**fields))
    model30.scene=scene
    print(s,len(replayed),sum(not z['membership_equal']for z in replayed),len(diagnostic),flush=True)
    return replayed,diagnostic
def write(name,rows):
    with (U/f'qa/{name}.csv').open('w')as h:
        c=csv.DictWriter(h,list(rows[0]));c.writeheader();c.writerows(rows)
if __name__=='__main__':
    setup();checks=[];diagnosis=[]
    for s in all_scenes:
        x,y=scene_rows(s);checks+=x;diagnosis+=y;t.cuda.empty_cache()
    write('previous',checks)
    write('margin',diagnosis)
    assert len(checks)==660 and len(diagnosis)==220
    assert all(x['order_equal']and x['membership_equal']for x in checks)

