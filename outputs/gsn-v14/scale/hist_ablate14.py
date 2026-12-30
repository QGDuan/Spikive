"""Historical 43 x five source prompts and 16 x two + 1 x four DTU projections.
Assemble each family's actual full run and controlled ablations by object.
There is no prediction, model selection or use of other prompts here.
"""
from pathlib import Path
import pandas as pd

here=Path(__file__).resolve().parent
metrics=here.parent/'metrics'
plans={'13':'V13','14A':'只换 W','14B':'关闭末拍读出','14C':'固定时间衰减','14D':'一阶方向核','14E':'关闭互惠与尺度修正','14':'完整'}
key=['teacher','scene','direction','idx','name','src','x','y','click','view','source','size','picked','gt_px']
reports=[]
for tag,title in plans.items():
    field=pd.read_csv(metrics/f'p11_W{tag}_views.csv',encoding='utf-8-sig')
    assert len(field)==3044 and field.method.eq('W'+tag).all()
    field=field.sort_values(key,ignore_index=True)
    assert not field.duplicated(key).any()
    if not reports:match=field[key]
    else:assert match.equals(field[key])
    take=field.direction.eq('A')&(field.source|field['size'].eq('dtu'))
    selected=field.loc[take].copy()
    selected['variant']='W'+tag
    selected['detail']=title
    assert selected.groupby('teacher').size().eq(251).all()
    reports.append(selected)
data=pd.concat(reports)
group=['teacher','scene','idx','name','size','variant','detail']
stats=['n','iou','biou','precision','recall','fp','fn','px','gt_px']
out=data.groupby(group,as_index=False).agg(views=('view','size'),**{f:(f,'mean')for f in stats})
assert len(out)==60*4*7
assert out.groupby('scene').views.first().map(int).to_dict()=={k:2 if k=='scan24' else 4 if k=='scan97' else 5 for k in out.scene.unique()}
assert out.groupby(['scene','idx']).views.nunique().max()==1
out.to_csv(here/'history14_ablate.csv',index=False,encoding='utf-8-sig')
print('All',len(data),'historical projections in src/DTU verified by prompt, picked ID and GT size.')
print('Rows in output',len(out))
