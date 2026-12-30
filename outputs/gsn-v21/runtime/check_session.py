"""Exercise the documented IPC path. Request actual physical IDs on every click.
This is an integration replay, separate from the same-ID projection benchmark."""
from session import Session
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from state import FIELDS,SCENES,J,read,meta,sha
W=J/'runtime'
def check(s,t):
    tag=s+'_'+t
    result=W/f'sessions/{tag}.json'
    if result.exists():return
    old=pd.read_csv(W/'binding.csv')
    old=old[(old.arm=='Support21')&(old.scene==s)&(old.teacher==t)].sort_values('q')
    with Session(s,t)as engine:
        assert engine.info['method']=='U21' and engine.info['state']=='Support21'
        uid=np.load(engine.ply.with_suffix('.u16.npy'))
        assert engine.info['u16_index']==sha(uid)
        series=[];camera=meta(J/'objects/cameras.json')[s]
        for c in (camera*8)[:8]:
            engine.query(view=c['view'],x=c['size'][0]//2,y=c['size'][1]//2,includeIds=True)
        for root in [J,J/'confirm']:
            qs=[r for r in read(root/'objects/query21.csv')if r['scene']==s]
            expected=meta(root/f'metrics/proof/{tag}_U21')['trace']['rec']
            for q,(row,item)in enumerate(zip(qs,expected,strict=True)):
                res=engine.query(view=int(row['src']),x=int(row['x']),y=int(row['y']),includeIds=True)
                current=np.asarray(res.pop('ids'),'<i4')
                assert len(current)==res['n']and sha(current)==res['idsHash']
                assert len(np.unique(current))==len(current)
                assert res['hit']==current[0] and uid[current[0]]==res['uid']
                match=res['uid']==item['seed']
                if match:assert res['sourceHash']==item['sha']and res['sourceN']==item['N']
                if root==J:
                    group=old.iloc[q]
                    assert int(group.hit)==res['hit']and group.idsHash==res['idsHash']
                series.append(dict(scene=s,teacher=t,q=q,split='main' if root==J else 'confirm',size=row['size'],
                    matched=int(match),**{k:v for k,v in res.items()if k not in ['events','waves']}))
        sample=series[0];q0=next(r for r in read(J/'objects/query21.csv')if r['scene']==s)
        pt=dict(view=int(q0['src']),x=int(q0['x']),y=int(q0['y']))
        # Errors must not corrupt the next state. Check that arbitrary input
        # labels and precomputed IDs cannot become prompts.
        for bad in [dict(pt,ids=[1,2]),dict(pt,teacher='foreign'),dict(pt,x=-1),dict(pt,x=float('nan')),dict(pt,origin=[0,0,0])]:
            try:engine.query(**bad)
            except (ValueError,TypeError):pass
            else:raise AssertionError('invalid prompt accepted')
        r=engine.query(**pt,includeOwners=True,includeIds=True)
        assert r['idsHash']==sample['idsHash']
        assert np.array_equal(np.sort(r['ids']),np.flatnonzero(np.isin(uid,r['ownerIds'])))
        c=next(c for c in camera if c['view']==pt['view'])
        extrinsic=engine.query(R=np.asarray(c['R']).reshape(-1).tolist(),T=c['T'],K=c['K'],x=pt['x'],y=pt['y'])
        assert extrinsic['idsHash']==r['idsHash']
        payload=dict(info=engine.info,rows=series,validated=True)
    assert not engine.ply.exists()
    result.parent.mkdir(exist_ok=True)
    result.write_text(json.dumps(payload))
    print(tag,len(series),round(max(r['roundtripMs']for r in series),2),flush=True)
def summarize():
    items=[meta(p)for p in sorted((W/'sessions').glob('*.json'))]
    assert len(items)==32 and all(x['validated']for x in items)
    a=pd.DataFrame([r for x in items for r in x['rows']])
    assert len(a)==732
    a.to_csv(W/'ipc.csv',index=False)
    rows=[]
    for split,b in a.groupby('split'):
        for label,y in [('all',b),*b.groupby('size')]:
            r=dict(split=split,size=label,n=len(y),match=int(y.matched.sum()),over100=int((y.roundtripMs>100).sum()),max=y.roundtripMs.max())
            for k in ['roundtripMs','ray','seg','expand','ms','cpu']:
                for p in [50,95,99]:r[k+str(p)]=y[k].quantile(p/100)
            rows.append(r)
    g=pd.DataFrame(rows)
    g.to_csv(W/'ipc_summary.csv',index=False)
    print(g[['split','size','n','match','over100','max','roundtripMs50','roundtripMs95','ms95']].round(3).to_string(index=False))
    print('Median CLI session construction ms',np.median([x['info']['startupMs']for x in items]))
if __name__=='__main__':
    if '--run'in sys.argv:
        for scene in SCENES:
            for teacher in FIELDS:check(scene,teacher)
    summarize()
