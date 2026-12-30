"""Verify replays against the sealed ordered trajectories after a raw camera ray pick."""
from verify_live import *
def run(s,t,mode):
    confirm=mode=='confirm';gap=mode=='gap'
    M=J/('rate' if mode=='rate' else 'confirm'if confirm else '')
    folder=M/('objects/extra/input_gap' if gap else 'objects')
    proof=M/('metrics/input_gap/proof' if gap else 'metrics/proof')
    name='U22R' if mode=='rate' else 'U22C' if confirm else 'U22'
    state='BoundShort' if mode=='bound' else 'Bound30' if mode=='long' else 'Bound15' if mode=='mid' else 'U16'
    tag=job(s,t);dest=RUNTIME/'validation'/f'{mode}_{tag}.json'
    if dest.exists():return
    rows=[r for r in read(folder/'query22.csv') if r['scene']==s]
    expected=meta(proof/f'{tag}_{name}.json')['trace']['rec']
    checks=[]
    with Session(s,t,state,name,'native')as service:
        p=service.ply;topology=meta(p)
        if state!='U16':
            parents=np.load(p.with_suffix('.parent.npy'));alias=np.load(p.with_suffix('.u16.npy'))
            base=np.load((LIVE/s/f'{t}.parent.npy'));assert np.array_equal(parents,base[alias])
        same=0
        for r,h in zip(rows,expected,strict=True):
            assert int(r['q'])==len(checks)
            b=service.query(view=int(r['src']),x=int(r['x']),y=int(r['y']),includeIds=True,includeOwners=True)
            ids=np.array(b.pop('ids'),dtype='i4');owners=np.array(b.pop('ownerIds'),dtype='i4')
            assert sha(ids)==b['idsHash'] and sha(owners)==b['sourceHash']
            if b['uid']==h['seed']:
                assert b['sourceHash']==h['sha']
                for k,v in b['events'].items():assert v==h[k],(tag,k,v,h[k])
                same+=1
            if state=='U16':
                assert b['hit']==h['seed'] and b['idsHash']==b['sourceHash']
            else:
                assert b['uid']==alias[b['hit']] and b['hit']==ids[0]
                assert np.array_equal(np.sort(ids),np.flatnonzero(np.isin(alias,owners)))
            if gap:assert b['status']=='missing_feature' and b['needsAnotherView']and b['n']==1
            checks.append(b)
    with dest.open('x')as f:json.dump(dict(s=s,t=t,mode=mode,name=name,state=state,ply=topology['ply_sha'],same=same,rows=checks),f)
    print(mode,tag,same,len(checks),flush=True)
if __name__=='__main__':
    (RUNTIME/'validation').mkdir(exist_ok=True)
    plan=[('scan97',t,'gap')for t in FIELDS]+[('scan97','sam1',k)for k in ('mid','long')]+[(s,t,k)for k in ('confirm','bound','rate')for s in SCENES for t in FIELDS]
    with ThreadPoolExecutor(2)as pool:list(pool.map(lambda x:run(*x),plan))
