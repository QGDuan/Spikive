"""One level and one cutoff tick per single 3-D stimulus, shared across all transfer views."""
import pandas as pd,numpy as np
from pathlib import Path
L=Path(__file__).resolve().parent
v=pd.read_csv(L/'views.csv')
a=v[v.source==0]
assert a.groupby(['panel','i']).ngroups==12
pts=[];slices=[];bestrows=[]
for (panel,i),g in v.groupby(['panel','i']):
    row=g.iloc[0]
    d={k:row[k] for k in ('panel','i','q','seed','scope','source_view','auto')}
    h=g[g.source==0]
    source=g[g.source==1].set_index(['level','tick'])
    assert h.view.nunique() in [1,2] and source.view.nunique()==1
    assert h.groupby(['level','tick']).view.nunique().eq(h.view.nunique()).all()
    d['views']=h.view.nunique()
    z=h.groupby(['level','tick','last','n','final'],as_index=False)[['iou','precision','recall','tp','fp','fn']].mean()
    z['src_iou']=[source.loc[(r.level,r.tick)].iou for r in z.itertuples()]
    z['order']=z.level.map(dict(part=0,middle=1,whole=2))
    z=z.sort_values(['iou','order','tick'],ascending=[False,True,True])
    assert len(z)==len(source)
    final=z[z.final==1];assert len(final)==3
    for key,opt in [('base',final[final.level==row.auto]),('choice',final),('prefix',z),('part',z[z.level=='part']),('middle',z[z.level=='middle']),('whole',z[z.level=='whole']),('auto_prefix',z[z.level==row.auto]),('final_part',final[final.level=='part']),('final_middle',final[final.level=='middle']),('final_whole',final[final.level=='whole'])]:
        win=opt.iloc[0]
        for k in ('level','tick','last','n','iou','src_iou','precision','recall'):
            d[key+'_'+k]=win[k]
        for r in g[(g.tick==win.tick)&(g.level==win.level)].to_dict('records'):
            bestrows.append(dict(mode=key,**r))
    d['gain_choice']=d['choice_iou']-d['base_iou']
    d['gain_prefix']=d['prefix_iou']-d['choice_iou']
    d['gain_vs_base']=d['prefix_iou']-d['base_iou']
    assert min(d['gain_choice'],d['gain_prefix'])>=-1.e-12
    d['before_final']=int(d['prefix_tick']<d['prefix_last'])
    pts.append(d)
    for val in z.to_dict('records'):slices.append(dict(panel=panel,i=i,scope=row.scope,source_view=row.source_view,**val))
df=pd.DataFrame(pts)
df.to_csv(L/'stimuli.csv',index=False)
pd.DataFrame(slices).to_csv(L/'prefixes.csv',index=False)
pd.DataFrame(bestrows).to_csv(L/'chosen-views.csv',index=False)
print(df[['panel','i','seed','scope','source_view','views','base_iou','choice_level','choice_iou','prefix_level','prefix_tick','prefix_last','prefix_iou','prefix_src_iou','prefix_precision','prefix_recall']].round(5).to_string(index=False))
d0=pd.concat([df,df.assign(panel='total')])
d0=pd.concat([d0,d0.assign(scope='both')])
stat=d0.groupby(['panel','scope'])[[k for k in df if k.endswith('_iou') or k.startswith('gain')or k.endswith('precision')or k.endswith('recall')]].mean()
stat['n']=d0.groupby(['panel','scope']).size()
stat['before_final']=d0.groupby(['panel','scope']).before_final.sum()
stat.to_csv(L/'summary.csv')
print(stat[['n','before_final','base_iou','choice_iou','prefix_iou','gain_choice','gain_prefix','prefix_precision','prefix_recall','prefix_src_iou','part_iou','middle_iou','whole_iou']].round(5).to_string())

