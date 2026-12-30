"""Independent optimizer check using finite synthetic graphs and explicit histories.

The Python oracle enumerates every (B,M) pair directly, keeping raw support
weights for each event. The C++ implementation instead bins by first rejection
and sufficient lag. Check all learned parameters, counters and held-out events.
"""
from __future__ import annotations
import json
import struct
from collections import Counter
import numpy as np
from temporal import ROOT,_native

M=(0,1,3)
B=(0,1,25,40,53)

def network(rng,n=121):
    code=[];row=[0];adj=[]
    for i in range(n):
        links=rng.choice(np.delete(np.arange(n),i),int(rng.integers(2,12)),replace=False)
        ws=rng.choice([1365,1550,2060,2600,4095],len(links),p=[.19,.15,.14,.23,.29])
        adj.append(list(zip(map(int,links),map(int,ws))))
        code.extend((v<<12)|w for v,w in adj[-1]);row.append(len(code))
    graph=np.array([n,len(code),*row,*code],'<u4')
    views=int(rng.integers(5,18))
    table=struct.pack('<II',n,views);evidence=[]
    labels=rng.integers(1,7,n)
    for v in range(views):
        quality=rng.integers(45,256,8,dtype='u1');quality[0]=0
        confidence=rng.integers(40,256,n,dtype='u1')
        confidence[rng.random(n)<.23]=0
        s=labels.copy()
        s[rng.random(n)<.13]=0
        s[rng.random(n)<.09]=7
        member=(rng.random((n,8))<.17).astype('u1')
        member[np.arange(n),s]=1
        member[:,0]=0
        table+=struct.pack('<III',n,8,1)+quality.tobytes()
        for i in range(n):
            bitset=sum(int(member[i,k])<<(8-k) for k in range(1,8))
            table+=struct.pack('<HB',int(s[i]),bitset)
        table+=np.arange(n,dtype='<u2').tobytes()+confidence.tobytes()
        evidence.append((s,quality.astype('i4'),confidence.astype('i4'),member))
    return graph,table,adj,evidence

def oracle(adj,views,draw,count,budget,cost):
    n=len(adj)
    saved=[[] for _ in range(n)];valid=[[] for _ in range(n)]
    parameters=np.zeros((2,n),'u1');stats=[0]*20
    for trial,seed in enumerate(map(int,draw)):
        source_rows=[(i,q[s[seed]],conf,m[:,s[seed]]) for i,(s,q,conf,m) in enumerate(views)]
        k=sum(weight*conf[seed]>=13770 for _,weight,conf,_ in source_rows)
        if k<2:continue
        train=trial<count
        stats[3 if train else 4]+=1
        p=np.zeros((2,n),'i4');w=p.copy()
        for idx,quality,conf,member in source_rows:
            joint=quality*np.minimum(conf,conf[seed])
            w[idx%2]+=joint;p[idx%2]+=joint*member
        seen={seed};queue=[seed];history=[[] for _ in range(n)]
        start=t=0
        while start<len(queue) and start<budget:
            t+=1;stop=min(budget,len(queue))
            for sender in queue[start:stop]:
                for j,amount in adj[sender]:
                    if j in seen:continue
                    history[j].append((t,amount))
                    lag=next((m for m in range(4) if sum(v for tau,v in history[j] if tau>=t-m)>=4095),None)
                    if lag is None:continue
                    seen.add(j);queue.append(j)
                    if train:stats[5+lag]+=1
                    for fold in (0,1):
                        alt=1-fold
                        if w[alt,j]<13770:continue
                        label=100*int(p[alt,j])>=53*int(w[alt,j])
                        datum=(lag,int(p[fold,j]),int(w[fold,j]),label)
                        (saved if train else valid)[j].append(datum)
            start=stop
        stats[17 if train else 18]+=int(len(queue)>budget)
    for j,pairs in enumerate(saved):
        stats[0]+=len(pairs);stats[1]+=int(bool(pairs))
        best=None
        for b,penalty in zip(B,[0,cost[2],cost[2]+1,cost[2]+2,cost[2]+3]):
            for m,surcharge in zip(M,[0,cost[3],cost[3]+1]):
                benefit=-penalty-surcharge
                for lag,p,w,label in pairs:
                    accepts=m>=lag and (w<13770 or 100*p>=b*w)
                    if lag==0 and not accepts:benefit+=1 if not label else -cost[0]
                    if lag!=0 and accepts:benefit+=1 if label else -cost[1]
                if best is None or benefit>best:
                    best=benefit;parameters[:,j]=m,b
        stats[2]+=best
        m,b=map(int,parameters[:,j])
        for lag,p,w,label in valid[j]:
            answer=m>=lag and (w<13770 or 100*p>=b*w)
            stats[9+4*int(lag>0)+2*int(label)+int(answer)]+=1
    return parameters,stats

def check(seed=8568):
    rng=np.random.default_rng(seed)
    learn=_native().learn
    rounds=12;params=0;events=0;checks=0;widths=Counter();biases=Counter()
    for trial in range(rounds):
        graph,table,adj,evidence=network(rng)
        n=len(adj);draw=rng.permutation(n).astype('<u4')
        probes=95;budget=(11,46,121)[trial%3]
        cost=(3,3,3,2) if trial%2==0 else (2,4,1,0)
        expected,ref=oracle(adj,evidence,draw,probes,budget,cost)
        costs=np.array(cost,'<i4');a=np.zeros((2,n),'u1');actual=np.zeros(20,'<u8')
        status=learn(graph.ctypes.data,table,draw.ctypes.data,probes,len(draw)-probes,budget,
                     costs.ctypes.data,a.ctypes.data,actual.ctypes.data)
        assert status==0 and np.array_equal(a,expected)
        assert actual.tolist()==ref
        params+=a.size;events+=ref[0];checks+=sum(ref[9:17])
        widths.update(map(int,a[0]));biases.update(map(int,a[1]))
    assert set(widths)==set(M) and set(biases)==set(B)
    result=dict(seed=seed,graphs=rounds,parameters=params,training_votes=events,
                validation_votes=checks,window=dict(widths),bias=dict(biases),failures=0)
    print(result)
    (ROOT/'metrics/temporal_fit_check.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':check()
