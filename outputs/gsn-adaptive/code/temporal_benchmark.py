"""Replay fixed keyboard/mouse probes on CPU. Never imported during fitting."""
from __future__ import annotations
from collections import defaultdict
import argparse
import csv
import json
import os
import random
import sys
import time
import numpy as np
from temporal import ROOT,OLD,SCENES,MODES,Temporal
sys.path.insert(0,str(OLD/'code'))
from relay_engine import Relay

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write(name,rows):
    with (ROOT/'metrics'/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def fnv(ids):
    h=2166136261
    for v in np.sort(ids):h=((h^int(v))*16777619)&0xffffffff
    return h

def timed(net,relay,events,reps,rng):
    methods=['relay','same','short','three','carry','stop','window','adaptive','guarded']
    calls={m:(lambda s,m=m:net.click(s,m)) for m in methods}
    calls['relay']=relay.click
    results=[defaultdict(list) for _ in events]
    for i in range(-1,reps):
        order=list(range(len(events)));rng.shuffle(order)
        for k in order:
            s=int(events[k]['seed']);rng.shuffle(methods)
            for m in methods:
                fn=calls[m]
                start=time.perf_counter_ns();cpu=time.thread_time_ns()
                result=fn(s)
                cost=time.thread_time_ns()-cpu;duration=time.perf_counter_ns()-start
                if i>=0:results[k][m].append((cost*1e-6,duration*1e-6))
    return results

def key(row):
    return tuple(row[k] for k in ['scene','direction','idx','click','src','seed'])

def run(reps=13):
    metrics=ROOT/'metrics'
    rng=random.Random(56);rows=[];info=[];checks=[]
    cpu=[r for r in read(OLD/'metrics/cpu.csv') if r['method']=='relay']
    assert len(cpu)==401 and len(set(map(key,cpu)))==401
    carry={key(r):r for r in read(OLD/'metrics/scores_memoryRoute.csv') if r['source']=='True'}
    for sc in SCENES:
        cases=[r for r in cpu if r['scene']==sc]
        relay=Relay(sc);net=Temporal(sc)
        data=json.loads((ROOT/f'models/{sc}_temporal.json').read_text())
        info.append(dict(scene=sc,n=net.n,parameters=net.model.nbytes,fit_s=data['fit_s'],
                         window0=data['window'].get('0',0),window1=data['window'].get('1',0),
                         window3=data['window'].get('3',0),learned_stops=net.n-data['stop'].get('0',0),
                         train_votes=data['training_votes'],train_usable=data['train_usable'],
                         validation_usable=data['validation_usable'],**data['validation']))
        independently_sampled=set(np.random.default_rng(data['probe_seed']).choice(net.n,
                    data['probes']+data['validation_probes'],replace=False)[:data['probes']].tolist())
        for z in cases:
            s=int(z['seed']);ids,ends,edges=relay.click(s)
            same=net.click(s,'same')
            assert np.array_equal(same[0],ids) and np.array_equal(same[1],ends) and same[2]==edges
            assert int(z['hash'])==fnv(ids) and int(z['second'])==net.trace()['second']
            c=carry[key(z)];long=net.click(s,'carry')
            assert len(long[0])==int(c['n']) and len(long[1])==int(c['waves']) and fnv(long[0])==int(c['hash'])
            checks.append(dict(scene=sc,seed=s,same=1,carry=1,probe_overlap=int(s in independently_sampled)))
        if not reps:continue
        sample=timed(net,relay,cases,reps,rng)
        for z,stats in zip(cases,sample):
            seed=int(z['seed'])
            for m in ['relay','same','short','three','carry','stop','window','adaptive','guarded']:
                ids,ends,reads=net.click(seed,'same' if m=='relay' else m)
                details=net.trace()
                if m=='relay':ids,ends,reads=relay.click(seed)
                cpu_ms,ms=np.median(stats[m],axis=0)
                basics={k:z[k] for k in ['scene','direction','idx','click','src','x','y','seed']}
                rows.append(dict(**basics,method=m,n=len(ids),reads=reads,hash=fnv(ids),
                                 ms=float(ms),cpu_ms=float(cpu_ms),cpu_pct=100*cpu_ms/ms,
                                 seen_train_emitter=int(seed in independently_sampled),
                                 **details))
        print(sc,len(cases),'OK',flush=True)
    summary=dict(same_ids_and_waves=len(checks),carry_n_hash_and_waves=len(checks),
                  unique_seeds=len({(z['scene'],z['seed']) for z in checks}),
                  random_emitter_overlap=sum(int(z['probe_overlap']) for z in checks),
                  repeats=reps,affinity=sorted(os.sched_getaffinity(0)))
    (metrics/'temporal_check.json').write_text(json.dumps(summary,indent=2)+'\n')
    write('temporal_fit.csv',info)
    if not reps:return
    write('temporal_cpu.csv',rows)
    groups={'all':lambda r:True,'local_route':lambda r:r['second']==0,
            'secondary_route':lambda r:r['second']==1,
            'centers':lambda r:r['scene'] not in ('scan24','scan97') and r['click']=='0' and r['direction']=='A',
            **{sc:(lambda r,sc=sc:r['scene']==sc) for sc in SCENES}}
    table=[]
    for group,fn in groups.items():
        for m in ['relay','same','short','three','carry','stop','window','adaptive','guarded']:
            z=[r for r in rows if r['method']==m and fn(r)]
            a=np.array([r['ms'] for r in z])
            b=np.array([r['cpu_ms'] for r in z])
            table.append(dict(group=group,method=m,n=len(z),median=float(np.median(a)),p95=float(np.percentile(a,95)),
                       mean=float(np.mean(a)),cpu_ms=float(np.median(b)),cpu_pct=100*b.sum()/a.sum(),
                       second=sum(r['second'] for r in z),queries_with_delayed=sum(r['delayed']>0 for r in z),
                       total_delayed=sum(r['delayed'] for r in z),
                       queries_with_learned_veto=sum(r['blocked']>0 and not r['second'] for r in z),
                       total_learned_veto=sum(r['blocked'] for r in z if not r['second'])))
    write('temporal_cpu_summary.csv',table)
    print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cpu',type=int,default=14)
    p.add_argument('--reps',type=int,default=13)
    a=p.parse_args()
    os.sched_setaffinity(0,{a.cpu})
    run(a.reps)
