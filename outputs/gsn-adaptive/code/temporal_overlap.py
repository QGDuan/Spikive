"""Exploratory, fixed 0.5 Jaccard diagnostic. No model or official result writes.

The branch selector only reads the first synchronous set, the existing
view-table estimates and routing trace. Outcomes are attached afterwards.
The check is post hoc because the underlying failure mode has been seen.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import tempfile
import time
from collections import defaultdict
import numpy as np
from temporal import ROOT,SCENES,Temporal
from temporal_budget import vote_impl
from temporal_benchmark import read,fnv

M=ROOT/'metrics'
ARMS=('old','control','guided')
METHODS=('same','adaptive','guarded')
KEY=('direction','idx','click','src')

def intersect_policy(l,g,a):
    """High agreement permits adaptive on the local route; zero count means unknown.

    g is estimated from a sampled support table and can be smaller than a.
    The clamp prevents an estimated union smaller than the known local set.
    """
    union=max(l,l+g-a)
    return bool(a and a*2>=union),a/union

def write(stem,rows):
    path=M/f'temporal_overlap_{stem}.csv'
    with tempfile.NamedTemporaryFile('w',encoding='utf-8-sig',newline='',dir=M,delete=False) as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
    os.replace(f.name,path)

def key(r):return tuple(r[k] for k in KEY)

def verify_seed(d,vote,s,expect=None):
    ids=d.click(s,'same')[0];z=d.trace()
    relay=z['second']
    if expect:
        assert all(z[k]==int(expect[k]) for k in ('first_n','first_admitted','second','effective_views'))
        assert fnv(ids)==int(expect['hash'])
    p=np.zeros(d.n,'i4');q=p.copy();k=vote(d.buf,s,p.ctypes.data,q.ctypes.data)
    assert k==z['effective_views']
    target=(p>=13770)&(100*p>=53*q);target[s]=True
    if relay:return None,None
    a=z['first_admitted'];l=z['first_n'];g=int(d.stats[s,0])
    hit=int(target[ids].sum());full=int(target.sum())
    assert not a or a==hit
    assert l==len(ids) and full>=hit and hit>=1
    if a==0:
        assert (k<3 or (g>3*l and 16*g>d.n) or (l==1 and d.stats[s,1]<.75))
    passed,score=intersect_policy(l,g,a)
    exact=hit/(l+full-hit)
    return dict(seed=s,base=l,estimate=g,count=a,k=k,
                estimated_j=score,early_exit=int(a==0),use_adaptive=int(passed),
                true_support=full,intersection=hit,exact_j=exact,exact_use=int(exact>=.5)),target

def one(arm,scene,vote):
    net=None
    if arm!='old':
        from stage import source
        net=source(scene,arm)/'net'
    name=scene if arm=='old' else f'{scene}_{arm}'
    model=ROOT/f'models/{name}_temporal.bin'
    cfg=json.loads(model.with_suffix('.json').read_text())
    d=Temporal(scene,net=net,model=model)
    raw=read(M/f'trace_{arm}_{scene}.csv')
    trace={key(r):r for r in raw if r['method']=='same'}
    grouped=defaultdict(dict)
    for r in read(M/f'results_{arm}_{scene}.csv'):
        if r['method'] in METHODS:grouped[key(r),r['view']][r['method']]=r
    out=[];views=[];probes=[];cache={}
    # Decide the policy for all clicks before reading any accuracy outcomes.
    for q,r in trace.items():
        s=int(r['seed'])
        if s<0 or int(r['second']):continue
        if s not in cache:cache[s]=verify_seed(d,vote,s,r)[0]
    assert all(r for r in cache.values())
    for (q,view),group in grouped.items():
        assert set(group)==set(METHODS)
        row=trace[q];s=int(row['seed'])
        route='miss' if s<0 else ('relay' if int(row['second']) else 'local')
        local=route=='local';diag=cache[s] if local else None
        selected='adaptive' if not local or diag['use_adaptive'] else 'same'
        ideal='adaptive' if not local or diag['exact_use'] else 'same'
        rec=group['same']
        scores={k:float(group[k]['iou']) for k in METHODS}
        meta=dict(arm=arm,scene=scene,direction=rec['direction'],idx=rec['idx'],click=rec['click'],
                  src=rec['src'],view=view,source=int(rec['source']=='True'),name=rec['name'],
                  size=rec['size'],center=int(rec['direction']=='A' and rec['click']=='0'))
        views.append(dict(**meta,route=route,seed=s,selected=selected,**scores,
                          conditional=scores[selected],dense_conditional=scores[ideal]))
        if not local or rec['source']!='True':continue
        n0,n1=int(group['same']['n']),int(group['adaptive']['n'])
        assert n0==diag['base']
        delta=scores['adaptive']-scores['same']
        out.append(dict(**meta,**diag,adaptive_n=n1,growth=n1/n0,growth10=int(n1>10*n0),
                  harm10=int(delta<-.1-1.e-12),expansion_harm10=int(n1>n0 and delta<-.1-1.e-12),
                  **scores,conditional=scores[selected]))
    assert len(out)==sum(int(r['seed'])>=0 and r['second']=='0' for r in trace.values())
    # Same reserved Gaussian IDs as the fit/validation split. No GT used here.
    ntrain=cfg['probes'];nv=cfg['validation_probes']
    assert ntrain==1024 and nv==128
    valid=np.random.default_rng(cfg['probe_seed']).choice(d.n,ntrain+nv,replace=False)[ntrain:]
    for s in map(int,valid):
        diag,target=verify_seed(d,vote,s)
        if not diag or diag['k']<2 or diag['true_support']<=1:continue
        j=d.click(s,'adaptive')[0]
        hit=int(target[j].sum())
        v=hit/(diag['true_support']+len(j)-hit)
        probes.append(dict(arm=arm,scene=scene,**diag,adaptive_n=len(j),growth=len(j)/diag['base'],
                           growth10=int(len(j)>10*diag['base']),teacher_adaptive=v))
    print(arm,scene,len(out),len(probes),'local',flush=True)
    return out,views,probes

def ratio(n,d):return n/d if d else ''
def mean(rows,k):return float(np.mean([r[k] for r in rows]))
def detection(arm,sc,source,rows,event,method):
    # A lower overlap ranks as higher risk; ties count 1/2.
    y=np.array([bool(r[event]) for r in rows])
    blocked=np.array([not bool(r['use_adaptive' if method=='estimated' else 'exact_use']) for r in rows])
    score=np.array([r['estimated_j' if method=='estimated' else 'exact_j'] for r in rows])
    p=np.sum(y);neg=np.sum(~y)
    auc=''
    if p and neg:
        diff=score[~y,None]-score[y][None,:]
        auc=float(((diff>0)+.5*(diff==0)).mean())
    tp=int(np.sum(y&blocked));fp=int(np.sum(~y&blocked))
    return dict(arm=arm,scene=sc,sample=source,event=event,method=method,n=len(rows),positive=p,
          flagged=int(blocked.sum()),true_positive=tp,false_positive=fp,false_negative=p-tp,
          precision=ratio(tp,tp+fp),recall=ratio(tp,p),specificity=ratio(neg-fp,neg),auc=auc,
          early_exit=sum(r['early_exit'] for r in rows),
          changed_from_dense=sum(r['use_adaptive']!=r['exact_use'] for r in rows))

def aggregate(done):
    clicks=[];views=[];probes=[];summary=[];projection=[]
    for arm in ARMS:
        chunks=[done[arm,sc] for sc in SCENES if (arm,sc) in done]
        if not chunks:continue
        x,y,z=([r for m in chunks for r in m[idx]] for idx in range(3))
        clicks.extend(x);views.extend(y);probes.extend(z)
        for sc in ('all',*SCENES):
            for bucket,src,events in [(x,'click',('growth10','harm10','expansion_harm10')),(z,'probe',('growth10',))]:
                rows=[r for r in bucket if sc=='all' or r['scene']==sc]
                if not rows:continue
                for ev in events:
                    for metric in ('estimated','dense'):
                        summary.append(detection(arm,sc,src,rows,ev,metric))
            selectors=dict(all=lambda r:True,source=lambda r:r['source'],transfer=lambda r:not r['source'],
                center_source=lambda r:r['center'] and r['source'],local_source=lambda r:r['route']=='local' and r['source'],
                small=lambda r:r['size']=='small',large=lambda r:r['size']=='large')
            for scope,test in selectors.items():
                rows=[r for r in y if (sc=='all' or r['scene']==sc) and test(r)]
                if not rows:continue
                cols=(*METHODS,'conditional','dense_conditional')
                projection.append(dict(arm=arm,scene=sc,scope=scope,n=len(rows),scenes=len(set(r['scene'] for r in rows)),
                    fallback=sum(r['selected']=='same' for r in rows),**{k:mean(rows,k) for k in cols},
                    delta_vs_same=mean(rows,'conditional')-mean(rows,'same'),
                    delta_vs_adaptive=mean(rows,'conditional')-mean(rows,'adaptive')))
    if clicks:write('click',clicks)
    if probes:write('probe',probes)
    if views:write('view',views)
    if summary:write('summary',summary)
    if projection:write('projection',projection)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--timeout',type=int,default=10800)
    args=parser.parse_args()
    vote=vote_impl()
    done={};start=time.monotonic()
    while True:
        for arm in ARMS:
            for sc in SCENES:
                if (arm,sc) in done:continue
                file=M/f'cpu_{arm}_{sc}.csv'
                # Wait for consensus_queue's atomic final write, avoiding half-updated inputs.
                if not file.exists() or not any(r['method']=='consensus' for r in read(file)):continue
                done[arm,sc]=one(arm,sc,vote)
                aggregate(done)
        if len(done)==len(ARMS)*len(SCENES):break
        if not args.watch:raise SystemExit(f'Only {len(done)}/24 arms ready. Use --watch to wait for remaining measurements.')
        if time.monotonic()-start>args.timeout:raise TimeoutError('incomplete measurements')
        time.sleep(5)
if __name__=='__main__':main()
