"""Crossed synapse, receiver and selection experiments. Scores are never used in fitting."""
import pandas as pd, numpy as np, json
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
out=Path(os.environ.get('V33M_METRICS','metrics'))
out.mkdir(parents=True,exist_ok=True)
def save(name,rows):
 pd.DataFrame(rows).to_csv(out/f'{name}.csv',float_format='%.9g',index=False)
def trace():
 a=pd.concat([pd.read_csv(f) for f in sorted(Path('unfold').glob('*.csv'))])
 assert len(a)==465*4*3 and not a.duplicated(['scene','batch','i','arm','level']).any()
 assert a['relu_rational_disagreement'].sum()==0
 w=a.groupby('arm')[['fired','relu','decisions','relu_rational_disagreement','xor','timing','terms']].sum()
 w['min_margin']=a.groupby('arm')['min_margin'].min()
 save('unfold',w.reset_index());save('precision_cases',a.query('timing>0 or xor>0'))
 print(w.to_string())
def collect():
 keys=['batch','scene','i','arm']
 frames=[]
 for fn in ['judge/final/points.csv','judge/matched/report/points.csv','eval_features/points.csv','eval_locklevel/points.csv']:
    f=pd.read_csv(fn,encoding='utf-8-sig').query("mode=='cross'").copy()
    assert not f.duplicated(keys).any()
    frames.append(f)
 t=pd.concat(frames,ignore_index=True)
 repeated=t[t.duplicated(keys,keep=False)]
 assert (repeated.groupby(keys)[['member','used_seed','views']].nunique(dropna=False)<=1).all().all()
 assert (repeated.groupby(keys)[['iou','precision','recall']].agg(lambda v:v.max()-v.min())<1.e-8).all().all()
 t=t.drop_duplicates(keys)
 paired=t.query("arm!='W14'")
 assert all(paired.groupby('arm').size()==465)
 assert all(paired.groupby('arm').views.sum()==781)
 assert (paired.groupby(keys[:3])[['used_seed','views','name','physical','size']].nunique(dropna=False)==1).all().all()
 assert len(paired.groupby(keys[:3]))==465
 assert t.physical.nunique()==19 and t.scene.nunique()==28
 assert len(t.query("arm=='W14'"))==260
 print('arms',len(t.arm.unique()),'pairs',len(t))
 return t
def measure(a):
 keys=['arm','scene','physical']
 v=a.groupby(keys)[['iou','precision','recall','fp_ratio','overrun']].mean()
 v['clicks']=a.groupby(keys).size();v['views']=a.groupby(keys).views.sum()
 for size in ('small','medium','large'):
    b=a[a['size']==size].groupby(keys)[['iou','precision','recall']].mean()
    v=v.join(b.add_prefix(size+'_'))
 v=v.reset_index()
 avg=v.groupby('arm').mean(numeric_only=True)*100.
 avg[['clicks','views']]=v.groupby('arm')[['clicks','views']].sum()
 avg['scenes']=v.groupby('arm').scene.nunique()
 avg['sources']=v.groupby('arm').physical.nunique()
 for size in ('small','medium','large'):
    avg[size+'_scenes']=v.groupby('arm')[size+'_iou'].count()
 return v,avg.reset_index()
def main():
 trace();t=collect()
 results=[];effects=[];scenes=[];by_method=[]
 base=dict(U='V33',M='V33M',T='V33Top',D='V33D')
 middle=dict(U='V33Mid',M='V33MMid',T='TMid',D='V33DMid')
 q=dict(U='V33Q',M='V33MQ',T='TQ',D='V33DQ')
 source=t[['scene','physical']].drop_duplicates().sort_values('scene').set_index('scene').physical
 assert source.index.is_unique
 for batch in ('main','confirm','clock','pooled'):
    a=t[t.batch==batch] if batch!='pooled' else t[t.arm!='W14']
    v,b=measure(a);scenes.append(v.assign(batch=batch));results.append(b.assign(batch=batch))
    for metric in ('iou','precision','recall','small_precision','small_iou','large_recall','large_iou'):
        mat=v.pivot(index='scene',columns='arm',values=metric).dropna()*100
        group=source.loc[mat.index]
        clusters,uniq=pd.factorize(group)
        n=len(uniq)
        if n<2:continue
        rng=np.random.default_rng(3228)
        weight=rng.multinomial(n,np.ones(n)/n,size=10000)[:,clusters].astype(float)
        weight/=weight.sum(1)[:,None]
        def stat(arm,term,x):
            mu=x.mean()
            lo,hi=np.percentile(weight@x.to_numpy(),[2.5,97.5])
            effects.append(dict(batch=batch,metric=metric,contrast=arm,term=term,delta=mu,lo=lo,hi=hi,up=int((x>1.e-6).sum()),down=int((x<-1.e-6).sum()),scenes=len(x),sources=n))
        for k,b0 in base.items():
            full=mat[b0]
            gains={r:full-mat[k+r] for r in ('Local','Time','Cross','Both','Analog')}
            gains.update({r:mat[k+r]-full for r in ('Selector','C1','C8','C576')})
            gains.update(Mid=mat[middle[k]]-full,Q=mat[q[k]]-full)
            if k=='U':control=gains
            else:
                stat(k+'-U','full',full-mat[base['U']])
                for k1,h,h0 in [('mid',middle[k],middle['U']),('quality',q[k],q['U']),('selector',k+'Selector','USelector')]+[(r,k+r,'U'+r) for r in ('Local','Time','Cross','Both','Analog','C1','C8','C576')]:
                    stat(k+'-U',k1,mat[h]-mat[h0])
            for j,value in gains.items():
                stat(k,j,value)
                if k!='U':stat(k+'-U interaction',j,value-control[j])
        for tag,l,r in [('M-sham','V33M','V33Sham'),('D-M','V33D','V33M'),('T-M','V33Top','V33M'),('TQ-U','TQ','V33'),('TQ-S','TQ','V33S'),('TQfp-TQ','TQfp','TQ'),('M-Q/Mid','V33MQ','V33MMid'),('M-U/selector','MSelector','USelector'),('T-U/selector','TSelector','USelector')]:
            stat(tag,'aux',mat[l]-mat[r])
        for k in base:
            stat(k,'C576-C1',mat[k+'C576']-mat[k+'C1'])
        for k in 'UT':
            c=k+'C576'
            fixed=mat[c+'Hold']-mat[base[k]]
            switch=mat[c]-mat[c+'Hold']
            assert np.allclose(fixed+switch,mat[c]-mat[base[k]])
            stat(k,'fixed_layer',fixed)
            stat(k,'switched_layer',switch)
            stat(k,'fixed_middle',mat[c+'Mid']-mat[middle[k]])
            if k=='U':ref=(fixed,switch,mat[c+'Mid']-mat[middle[k]])
            else:
                for j,label in enumerate(('fixed_layer','switched_layer','fixed_middle')):
                    stat('T-U interaction',label,(fixed,switch,mat[c+'Mid']-mat[middle[k]])[j]-ref[j])
        if batch=='main':
            for arm in ['V33','V33M','V33Top','TQ','V33Q','V33S']:stat(arm+'-W14','context',mat[arm]-mat['W14'])
 save('summary',pd.concat(results));save('effects',effects);save('scenes',pd.concat(scenes))
 ef=pd.DataFrame(effects)
 save('paired_iou',ef.query("batch=='pooled' and metric=='iou'"))
 b=pd.concat(results)
 print(b.query("batch=='pooled'")[['arm','iou','small_precision','large_recall']].round(2).to_string(index=False))
if __name__=='__main__':main()
