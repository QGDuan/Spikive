"""Post-fit diagnostics of previously published points only."""
from scale14 import *
import csv
prior=list(csv.DictReader(open('old_diagnosis.csv',encoding='utf-8-sig')))
def task(sc,t,unused):
    data,W,G,m,area,a,d,v,L,F,S,H,cut,extend=field(sc,t)
    _,_,codes,_,_=data
    _,_,U=load(sc,t,('assoc','contrast'))
    A,P=[to(u.copy()).float()/255 for u in U.values()]
    Z=(W.square()@m)[:,None]; U=(W.square()@area)[:,None]
    b=1-cdf(Z[:,0],m)[:,None]
    N=G.clone();N.fill_diagonal_(0)
    e=W.square()*m[None]
    N=N/N.sum(1,keepdim=True).clamp_min(1e-8)
    B=W.clone();B.fill_diagonal_(0)
    R=mat(B,N.T).clamp(0,1)
    wt=normalize(B*m.sqrt()[None])
    incoming=normalize(B.T*m.sqrt()[None])
    p=mat(wt,wt.T).clamp(0,1)
    q=mat(incoming,incoming.T).clamp(0,1)
    peer=(p*q).sqrt()
    scale=odds(W*(1.-cut),extend)
    def align(x,y):return 2*((x*y)@m)/(((x*x+y*y)@m).clamp_min(1e-4))
    def res(x):return (e*x).sum(1)/Z[:,0].clamp_min(1e-4)
    # estimate how many peer addresses physically support the source at a critical threshold
    strength=W.square()*(1-W).square();wt=strength*m
    def amb(x):return (wt*x).sum(1)/wt.sum(1).clamp_min(1e-4)
    shrunk=(scale.square()@m)/Z[:,0].clamp_min(1e-4)
    expanded=(A.square()@m)/Z[:,0].clamp_min(1e-4)
    sharp=(P.square()@m)/Z[:,0].clamp_min(1e-4)
    cuts=(e*cut).sum(1)/Z[:,0].clamp_min(1e-4)
    agreement=align(W,A)
    prog=align(W,L)
    broad=align(W,F)
    scatter=(S.square()@m)/Z[:,0].clamp_min(1e-4)
    mixed=[a,d,v,b,Z/m.sum(),U/area.sum(),(A.square()@m)/m.sum(),cuts,expanded,shrunk,sharp,agreement,prog,broad,scatter,amb(R),amb(peer),amb(extend),amb(cut),res(1.-peer),amb(W.T),amb(A),res(A),res(S),res(H),res(F),amb(1.-both(H))]
    X=torch.stack([x.ravel()for x in mixed],1).cpu().numpy()
    labels='a d v b mass area assoc cuts expanded shrunk sharp agreement prog broad scatter R peer ext veto div WT A act small large F coarse'.split()
    assert len(labels)==X.shape[1]
    for row in prior:
        if row['scene']==sc and row['teacher']==t:
            addr=codes[int(row['picked'])]
            out.append(dict(row,**dict(zip(labels,X[addr]))))
out=[];run(task,[])
with open('old_fields.csv','w',encoding='utf-8-sig')as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
