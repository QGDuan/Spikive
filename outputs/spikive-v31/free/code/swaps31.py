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
    # Exact replacement interventions hold all other factors at V31 values.
    # Scale response and coefficient are separate as well as jointly restored.
    bias_map={
        "b":new_bias[ids]+old["b"]-m["b"],
        "p":new_bias[ids]+(old["pair"]-m["pair"])*(sim[ids]-c),
        "u":new_bias[ids]+(old["context"]-m["context"])*z,
        "Z":new_bias[ids]+m["context"]*(float(z0)-z),
        "uZ":new_bias[ids]+old["context"]*float(z0)-m["context"]*z,
        "bp":old_bias[ids]+m["context"]*z-old["context"]*float(z0),
        "buZ":old_bias[ids]+(m["pair"]-old["pair"])*(sim[ids]-c),
        "puZ":old_bias[ids]+m["b"]-old["b"],
        "B":old_bias[ids]}
    drive_map={
        "G":lo*f1,
        "W":hi*drive(W0*amp1,m["rho"]),
        "h":hi*drive(W1*amp0,m["rho"]),
        "rho":hi*fw,
        "Wh":hi*drive(W0*amp0,m["rho"]),
        "Whrho":hi*f0,
        "D":lo*f0}
    tests={k:(v+hi*f1)for k,v in bias_map.items()}
    tests.update({k:new_bias[ids]+v for k,v in drive_map.items()})
    rescue={k:((x>=0)&deficits) for k,x in tests.items()}
    for name,flag in rescue.items():
        trial['swap_'+name]=int(flag.sum())
    assert trial['swap_B']==trial['rescue_bias'] and trial['swap_D']==trial['rescue_drive']
    B=rescue['B'];D=rescue['D']
    trial['B_only']=int((B&~D).sum())
    trial['D_only']=int((D&~B).sum())
    trial['either']=int((D&B).sum())
    trial['joint_only']=int((deficits&~B&~D).sum())
    trial['joint_all']=int((deficits&(u0>=0)).sum())
    trial['min_old_margin_at_lost']=float(u0[lost].min())if lost.any()else 0.
    return trial

@t.inference_mode()
def diagnostic(s,items):
    f=Field(s);model30.scene=lambda k:f.e
    prev=Observed(s)
    rows=[]
    for item in items:
        seed=int(item["seed"])
        x=decompose(f,prev,seed)
        assert x['event_sha']==item['event_sha']and x['prev_event_sha']==item['prev_event_sha']
        for k in ('lost','capped','weak','untouched','fail_at_prior_tick','rescue_bias','rescue_drive'):
            assert x[k]==int(item[k])
        rows.append(dict(scene=s,q=item['q'],**x))
    model30.scene=scene
    print(s,len(rows),flush=True)
    return rows
if __name__=='__main__':
    setup()
    with (U/'qa/margin.csv').open()as f:
        points=list(csv.DictReader(f))
    all_records=[]
    for s in all_scenes:
        items=[r for r in points if r['scene']==s and r['group']=='predictions']
        all_records+=diagnostic(s,items)
        t.cuda.empty_cache()
    with (U/'diagnostic/swaps.csv').open('w')as f:
        c=csv.DictWriter(f,list(all_records[0]));c.writeheader();c.writerows(all_records)
