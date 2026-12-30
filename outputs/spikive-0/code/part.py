"""Post hoc, paired interventions on the jointly fitted network. No retraining or model selection."""
from base import *
import pandas as pd
J=N/'judge'
sys.modules.pop('base',None)
sys.path.insert(0,str(J))
os.environ['M']=str(E/'judge')
from project_trial import optical,projection,measure,torch,ROOTS,C
s='d_kitchen'
arm={'M':{'before':'V0.0','joint':'V0.1-M'},'U':{'before':'Init','joint':'V0.1'}}
@torch.inference_mode()
def audit():
 model,cols,ply_sha=optical(s,'legacy');n=len(cols)
 d=pd.read_csv(N/'qa/threshold.csv',keep_default_na=False)
 pred=np.fromfile(E/'work/threshold.bin','u1').reshape(len(d),-1);assert pred.shape[1]==(n+7)//8
 assert len(d)==18*2*7 and not d.duplicated(['branch','batch','i','intervention']).any()
 for k,r in d.iterrows():
    assert sha(pred[k])==r.member and np.unpackbits(pred[k]).sum()==r.selected and np.unpackbits(pred[k])[r.seed]
 ref=pd.read_csv(J/'views.csv',keep_default_na=False)
 ref=ref[(ref.scene==s)&(ref.source==0)].copy().merge(d[['batch','i','part']].drop_duplicates(),on=['batch','i'])
 source=ref[ref.arm=='V0.0']
 results=[]
 for v,views in source.groupby('view'):
    cam=C[s,int(v)]; w,h=cam['size']
    join=d.reset_index().merge(views,on=['batch','i','part'],suffixes=('_d','_v'))
    assert len(join)==len(views)*14 and (join.seed_d==join.seed_v).all()
    picked={int(k):pred[int(k)]for k in join['index']}
    output=projection(model,cols,cam,picked)
    cov=output['coverage']
    for _,r in join.iterrows():
        index=r['index'];bits=output[index]
        with np.load(ROOTS[r.batch]/f'references/{s}_{v}.npz')as z:target=z[f'{r.x}_{r.y}'][int(r.k)]
        assert sha(target)==r.ref and sha(cov)==r.visible
        x=measure(bits,target,cov,w*h)
        if r.intervention in ('before','joint'):
            gold=ref[(ref.arm==arm[r.branch][r.intervention])&(ref.view==v)&(ref.batch==r.batch)&(ref.i==r.i)]
            assert len(gold)==1
            a=gold.iloc[0];assert a.member==r.member_d and a['mask']==sha(bits) and abs(a.iou-x['iou'])<1e-9
        results.append(dict(branch=r.branch,intervention=r.intervention,part=r.part,batch=r.batch,i=r.i,view=v,seed=r.seed_d,member=r.member_d,mask=sha(bits),**x))
 v=pd.DataFrame(results);v.to_csv(N/'qa/part-views.csv',index=False)
 groups=['branch','part','intervention']
 z=v.groupby(groups+['batch','i'])[['iou','precision','recall']].mean().reset_index().groupby(groups)[['iou','precision','recall']].mean().join(d.groupby(groups)[['selected','touched','fire','terminal','unreachable']].mean())
 z.to_csv(N/'results/part.csv')
 print(z.loc['M'].round(4).to_string())
 print(len(v),len(source))
if __name__=='__main__':audit()
