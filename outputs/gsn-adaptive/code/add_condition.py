from eval_extended import *
from stage import STEPS

@torch.no_grad()
def add(sc,arm,mode='guarded'):
    f=M/f'results_{arm}_{sc}.csv'
    out=S.read(f)
    if mode in {z['method'] for z in out}:return
    tracefile=M/f'trace_{arm}_{sc}.csv'
    calls=[r for r in S.read(tracefile) if r['method']!=mode]
    pending={}
    table={}
    path,net,model=dataset(sc,arm)
    d=Temporal(sc,net,model)
    base=[r for r in out if r['method']=='adaptive']
    for z in base:
        s=int(z['seed'])
        if s in table:continue
        ids,ends,reads=d.click(s,mode)
        table[s]=dict(method=mode,n=len(ids),hash=fnv(ids),reads=reads,**d.trace())
        if not np.array_equal(np.sort(ids),np.sort(d.click(s)[0])):
            pending[s]=ids
    if pending:
        device=S.setup_device()
        R=S.Renderer(path)
        labels=list(S.ground_truth(RUN/'scenes'/sc,R))
    snapshots=W/'masks'/arm
    for r in base:
        s=int(r['seed']);idx=int(r['idx']);t=int(r['view'])
        z={k:table[s].get(k,v)for k,v in r.items()}
        if s in pending:
            gt,neg=labels[idx][-1][t]
            raw,A,_=paint(R,t,pending[s])
            pred=raw>=.5
            z.update(S.score(pred,gt),norm_iou=S.score((A>.05)&(raw>=.5*A),gt)['iou'],bleed=int((pred&neg).sum()) if neg is not None else '')
        out.append(z)
        if int(r['click'])==0 and r['direction']=='A':
            file=snapshots/f'{sc}_{idx}_{t}.npz'
            q=dict(np.load(file));q[mode]=pred if s in pending else q['adaptive']
            np.savez_compressed(file,**q)
    S.save(tracefile,calls+[{**r,**table[int(r['seed'])]} for r in calls if r['method']=='adaptive'])
    S.save(f,out)
    print(sc,arm,len(pending),'changed sets of',len(table),flush=True)
if __name__=='__main__':add(*sys.argv[1:])

