"""Target-level checks, matched mask factorization and duration accounting."""
from audit5 import *
def factorize(old,new):
    def f(r):
        area=int(r['gt_px']);covered=round(float(r['coverage'])*area)
        miss=int(r['fn'])-(area-covered)
        assert 0<=miss<=covered
        recall=(covered-miss)/area;no_spill=area/(area+int(r['fp']))
        assert abs(recall*no_spill-float(r['iou']))<1e-9
        return covered/area,miss/area,no_spill,recall
    c,m,h,r=f(old);C,M,H,R=f(new)
    grad=dict(coverage=(C-c)*(h+H)*.5,covered_selection=(m-M)*(h+H)*.5,spill=(H-h)*(r+R)*.5)
    assert abs(sum(grad.values())-float(new['iou'])+float(old['iou']))<1e-9
    return grad
def diagnostics(scenes):
    data=datasets(scenes)
    for sc in scenes:
        for arm in ('key','geo','mass','input'):
            if (M/f'relative_{arm}_{sc}.csv').exists():
                append(data,arm,read(M/f'eval_{arm}_{sc}.csv'),['joint'])
                append(data,arm,read(M/f'relative_{arm}_{sc}.csv'))
    table=[];effects=[];ranking=[];steps=[]
    for name,d in data.items():
        if name not in ['v4.guarded','v5.guarded','v5.near','v5.joint','v5.relative','v5.aligned','v5.aligned_scale',
              'paired.guarded','paired.joint','paired.relative','key.joint','key.relative','input.joint','input.relative','geo.joint','geo.relative','mass.joint','mass.relative']:continue
        for q,t in d.items():
            if t['source']!='True' or t['direction']!='A' or t['click']!='0':continue
            x=[r for r in d.values() if r['source']=='True' and r['direction']=='A' and r['scene']==t['scene'] and r['idx']==t['idx']]
            cross=[r for r in d.values() if r['source']=='False' and r['direction']=='A' and r['scene']==t['scene'] and r['idx']==t['idx']]
            a=np.array([float(r['iou']) for r in x])
            table.append(dict(config=name,scene=t['scene'],idx=t['idx'],name=t['name'],size=t['size'],center=t['iou'],
                n=len(a),mean=float(a.mean()),worst=float(a.min()),spread=float(a.max()-a.min()),misses=sum(int(r['seed'])<0 for r in x),
                center_recall=t['recall'],center_precision=t['precision'],coverage=t['coverage'],cross_mean=float(np.mean(
                     [float(z['iou']) for z in cross])) if cross else ''))
    for a,b in [('v4.guarded','v5.joint'),('v4.guarded','v5.aligned_scale'),('paired.guarded','v5.guarded'),('v5.joint','v5.aligned_scale'),
                ('v5.joint','key.joint'),('key.joint','input.joint'),('key.relative','input.relative'),('key.joint','geo.joint'),('key.joint','mass.joint'),('geo.joint','input.joint'),('mass.joint','input.joint')]:
        if b not in data or a not in data:continue
        for q,t in data[b].items():
            if q not in data[a]:continue
            old=data[a][q];g=factorize(old,t)
            effects.append(dict(base=a,test=b,**{k:t[k]for k in (*PAIR_KEYS,'name','source','size')},before=old['iou'],after=t['iou'],
                                 delta=float(t['iou'])-float(old['iou']),**g))
    for m in ['v5.joint','v5.relative','v5.aligned','v5.aligned_scale']:
        refs=[z for z in effects if z['base']=='v4.guarded' and z['test']==m and z['source']=='True']
        for r in sorted(refs,key=lambda r:r['delta']):
            ranking.append(r)
    for sc in scenes:
        q=json.loads((OUT/'models'/f'aligned_{sc}.json').read_text())
        for k,(tn,fp,fn,tp) in q['confusion_TN_FP_FN_TP'].items():
            steps.append(dict(scene=sc,method=k,votes=tn+fp+fn+tp,tn=tn,fp=fp,fn=fn,tp=tp,acc=(tn+tp)/max(1,tn+fp+fn+tp),
                      true_positive_rate=tp/max(1,fn+tp),true_negative_rate=tn/max(1,tn+fp)))
    output('targets5',table);output('effects5',effects);output('risk5',ranking);output('probe5',steps)
    print(len(table),'target comparisons,',len(effects),'paired counterfactual accounting checks')
if __name__=='__main__':diagnostics([x for x in SCENES if built(x)])
