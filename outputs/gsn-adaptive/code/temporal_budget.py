"""Is the learned timing policy undertrained? Nested training sets and fixed
held-out emitter IDs. The teacher is the training-view table; no image labels
or evaluation clicks are accessed here. Never writes to released weights."""
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from temporal import ROOT,LAB,SCENES,Temporal,_native,_sha
import csv

def save(name,rows):
    with (ROOT/'metrics'/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)

def vote_impl():
    with tempfile.TemporaryDirectory() as td:
        so=Path(td)/'votes.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',
                        str(LAB/'code/accumulate.cpp'),'-o',str(so)],check=True)
        fn=ct.CDLL(str(so)).vote
        fn.argtypes=[ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        fn.restype=ct.c_int
        return fn

counts=(256,1024,4096)
modes=('same','short','three','carry','window','stop','adaptive','guarded')

def evaluate_scene(sc,d,report,vote):
    learn=_native().learn
    fit_rows=[];pred=[]
    assert report['probes']==1024 and report['validation_probes']==128
    n=d.n
    draw=np.random.default_rng(report['probe_seed']).choice(n,1152,replace=False).astype('<u4')
    valid=draw[1024:]
    extra=np.random.default_rng(113005).choice(np.setdiff1d(np.arange(n),draw),3072,replace=False)
    train=np.r_[draw[:1024],extra].astype('<u4')
    assert not np.intersect1d(train,valid).size
    costs=np.array(report['costs'],dtype='<i4')
    choices={}
    for size in counts:
        emit=np.r_[train[:size],valid]
        a=np.zeros((2,n),'u1');m=np.zeros(20,'<u8')
        t0=time.perf_counter()
        status=learn(d.graph.ctypes.data,d.buf,emit.ctypes.data,size,len(valid),report['budget'],
                     costs.ctypes.data,a.ctypes.data,m.ctypes.data)
        elapsed=time.perf_counter()-t0
        assert not status
        if size==1024:assert np.array_equal(a,d.model)
        choices[size]=a
        mt=list(map(int,m))
        v=mt[9:17]
        neg0,neg1,pos0,pos1,dneg0,dneg1,dpos0,dpos1=v
        gain=neg0-costs[0]*pos0+dpos1-costs[1]*dneg1
        # Hypothesis count = 2 folds per eligible source/receiver event.
        # These are not independent samples.
        total=sum(v);correct=neg0+pos1+dneg0+dpos1
        base=pos0+pos1+dneg0+dneg1
        cost0=neg0+neg1+dpos0+dpos1
        fit_rows.append(dict(scene=sc,training=size,fit_usable=mt[3],validation_usable=mt[4],
              neurons=n,with_evidence=mt[1],positive_window=int((a[0]>0).sum()),learned_veto=int((a[1]>0).sum()),
              fit_seconds=elapsed,model_sha256=_sha(a),probe_sha256=_sha(emit[:size]),
              heldout_sha256=_sha(valid),fold_votes=total,
              sync_correct=base,policy_correct=correct,sync_cost=cost0,
              policy_cost=cost0-gain,cost_gain=gain))
    # Original release, followed by nested low- and high-budget schedules.
    # Use the exact same emissions and receiver IDs for a given reconstruction.
    for s in valid:
        p=np.zeros(n,'i4');q=np.zeros(n,'i4')
        k=vote(d.buf,int(s),p.ctypes.data,q.ctypes.data)
        if k<2:continue
        target=(p>=13770)&(100*p>=53*q);target[s]=True
        expected=int(target.sum())
        if expected<=1:continue
        for size in (1024,256,4096):
            d.model[:]=choices[size]
            for mode in (modes if size==1024 else ('adaptive','guarded')):
                ids,ends,reads=d.click(s,mode)
                active=d.trace()
                hits=int(target[ids].sum())
                overlap=hits/(expected+len(ids)-hits)
                pred.append(dict(scene=sc,seed=int(s),training=size,mode=mode,
                     route='relay' if active['second'] else 'local',teacher=expected,
                     predicted=len(ids),tp=hits,iou=overlap,
                     delayed=active['delayed'],blocked=active['blocked'],
                     base=active['first_n'],growth=len(ids)/active['first_n']))
    return fit_rows,pred

def summarize(pred):
    stats=[]
    for sc in ('all',*SCENES):
        for r in ('both','local','relay'):
            for size in counts:
                for mode in (modes if size==1024 else ('adaptive','guarded')):
                    z=[a for a in pred if a['training']==size and a['mode']==mode and
                       (sc=='all' or a['scene']==sc) and (r=='both' or a['route']==r)]
                    if not z:continue
                    tp=sum(a['tp'] for a in z)
                    union=sum(a['teacher']+a['predicted'] for a in z)-tp
                    stats.append(dict(scene=sc,route=r,training=size,mode=mode,
                        n=len(z),macro=np.mean([a['iou'] for a in z]),micro=tp/union,
                        over_2x=sum(a['growth']>2 for a in z),over_10x=sum(a['growth']>10 for a in z),
                        delayed=sum(a['delayed'] for a in z),blocked=sum(a['blocked'] for a in z)))
    return stats

def main():
    vote=vote_impl()
    fit_rows=[];pred=[]
    for sc in SCENES:
        report=json.loads((ROOT/f'models/{sc}_temporal.json').read_text())
        fit,cases=evaluate_scene(sc,Temporal(sc),report,vote)
        fit_rows.extend(fit);pred.extend(cases)
        print(sc,'checked',flush=True)
    stats=summarize(pred)
    save('temporal_budget.csv',fit_rows)
    save('temporal_budget_probe.csv',pred)
    save('temporal_budget_summary.csv',stats)

if __name__=='__main__':main()
