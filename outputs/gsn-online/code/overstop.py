"""Separate loss of reachable foreground from spill and route switches, using archived 3D IDs."""
from audit5 import *
from scalebatch import load_aligned,reference_click
from eval5 import fnv
from score_diagnostics import factorize
def experiment(sc):
    m=read(M/f'global5_{sc}.csv')
    p,s=load_aligned(sc,archive=True)
    original=p.model.copy()
    policies={'default':original}
    for t,delta in [('minus5',-5),('plus5',5)]:
        w=original.copy()
        g=w[1:];g[g>0]=np.clip(g[g>0].astype('i4')+delta,1,100).astype('u1')
        policies[t]=w
    w=original.copy();w[0]=0;policies['sync_only']=w
    w=original.copy();w[1]=0;w[2]=53;policies['fixed_b']=w
    data={t:{key(z):z for z in m if z['method']==t and z['source']=='True'} for t in policies}
    rows=[]
    for q,r in data['default'].items():
        seed=int(r['seed'])
        if seed<0:continue
        ans={};stats={}
        for t,policy in policies.items():
            p.model[:]=policy;z=data[t][q]
            ids=reference_click(p,s,seed)
            assert len(ids)==int(z['n']) and fnv(ids)==int(z['hash']) and z['seed']==r['seed']
            ans[t]=ids;stats[t]=p.trace()|dict(scale=s.last['route'])
        for t in list(ans)[1:]:
            base=ans['default'];alt=ans[t]
            u,v=stats['default'],stats[t]
            intersect=len(np.intersect1d(base,alt,assume_unique=True))
            z=data[t][q]
            eff=factorize(r,z);assert eff['coverage']==0.
            rows.append(dict(scene=sc,idx=r['idx'],direction=r['direction'],click=r['click'],name=r['name'],size=r['size'],arm=t,
                    old_n=len(base),new_n=len(alt),added=len(alt)-intersect,lost=len(base)-intersect,J=intersect/(len(base)+len(alt)-intersect),
                    route_changed=u['second']!=v['second'],scale_changed=u['scale']!=v['scale'],base_scale=u['scale'],test_scale=v['scale'],
                    base_blocked=u['blocked'],test_blocked=v['blocked'],base_delayed=u['delayed'],test_delayed=v['delayed'],
                    base_iou=r['iou'],test_iou=z['iou'],delta=float(z['iou'])-float(r['iou']),**eff))
    return rows
if __name__=='__main__':
    records=[]
    for sc in SCENES:records.extend(experiment(sc))
    assert len(records)==394*4
    output('overstop5',records)
    report=[]
    for arm in ['minus5','plus5','fixed_b','sync_only']:
        for group in ['source','center','small','large']:
            q=[r for r in records if r['arm']==arm and (group=='source' or r['size']!='dtu' and r['direction']=='A' and r['click']=='0' and group in ('center',r['size']))]
            a=np.array([r['delta'] for r in q])
            rec=dict(arm=arm,group=group,n=len(q),different=sum(r['J']!=1 for r in q),
                     reroute=sum(r['route_changed']or r['scale_changed'] for r in q),win=int((a>1e-9).sum()),loss=int((a<-1e-9).sum()),delta=a.mean(),
                     low=a.min(),high=a.max(),**{k:float(np.mean([z[k]for z in q]))for k in ('J','covered_selection','spill')})
            report.append(rec)
            if group=='center':
                for i in [a.argmin(),a.argmax()]:
                    z=q[i];print(arm,z['scene'],z['name'],round(z['delta']*100,3),z['old_n'],z['new_n'],z['route_changed'],z['scale_changed'])
    output('overstop5_summary',report)
