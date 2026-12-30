"""Old development cases only, test functional assumptions. No update of model weights."""
from readout import *
import json,glob,pandas as pd
x=[i for f in sorted(glob.glob('triple/old/*.json')) for i in json.load(open(f)) if i['mode']=='Nested']
d=pd.read_csv('triple/points.csv')
r=Readout(json.load(open('learn/readout.json')))
def test(method):
 y=np.stack([r.expect(z) for z in x]);raw=np.stack([context(z) for z in x])
 z=(y-r.base)/r.std
 b=z[:,:3].mean(1);e=z[:,4];f=z[:,3]
 net=np.asarray([(i['whole_log_count']-r.norm[r.features.index('whole_log_count')])/r.scale[r.features.index('whole_log_count')] for i in x])
 inner,mid,outer=y[:,5:].T
 # Different cues for spatial support and brakes, in units learned from the same 896 training prompts.
 for label,sup in dict(energy=b,extent=e,size=net,combined=(b+e+net)/3,both=(b+e)/2,resistant=np.minimum(e,b),generous=np.maximum(b,e),deduct=b-np.maximum(e-b,0)*.5,consensus=np.minimum(b,net)).items():
    for safety in [0,.5,1]:
        # only expand beyond this field if evidence is convincing
        can=(np.minimum(raw[:,7],2*outer-raw[:,7])>0)
        whole=(sup>=-safety)|can
        middle=np.minimum(2*(2*mid-raw[:,6])-(2*inner-raw[:,5]),2*raw[:,6]-raw[:,5])>=0
        sel=np.where(whole,'whole',np.where(middle,'middle','part'))
        rows=[dict(scene=i['scene'],i=i['i'],arm='Nested_'+k)for i,k in zip(x,sel)]
        p=d.merge(pd.DataFrame(rows))
        g=p.groupby(['size','scene'])[['iou','precision','recall','fp_frame']].mean().groupby('size').mean()
        print('%12s'%label,safety, ' '.join(a[0] for a,i in zip(sel,x) if i['scene']=='d_kitchen' and i['i']>5),*(round(v*100,1) for v in [p.groupby('scene').iou.mean().mean(),*g.loc['large',['iou','recall']],*g.loc['small',['iou','precision','fp_frame']]]))
test('if')

