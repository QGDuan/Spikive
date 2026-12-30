"""Measure training-target coverage of historic click rows. Descriptive only. No fitting."""
from analysis import J,B,R,ARMS,pd,np,hd,read,save
import sys
def audit():
    old=pd.read_csv(B/'orders.csv')
    old=old[['batch','scene','i','seed']]
    assert len(old)==465 and not old.duplicated(['scene','seed']).any()
    rows=[]
    for s,shots in old.groupby('scene'):
        q=shots.seed.values
        a=R.parent/f'training/{s}/f.f32'; path=R.parent/f'with-mask/{s}/target.npz'
        assert hd(a)==read(B/f'base/{s}.json')['binding']['feature']
        assert hd(path)==read(path.with_suffix('.json'))['sha']
        f=np.memmap(a,'<f4',mode='r').reshape(-1,32)
        with np.load(path,allow_pickle=False)as z:
            den=z['den'][:,q];yes=z['yes'][:,q]
            assert (yes<=den).all() and not set(z['seeds'])&set(q)
            valid=(f[q]**2).sum(1)>.5
            rows.append(shots.assign(valid=valid,observations=den.sum(0),positive=yes.sum(0),anchors=(den>0).sum(0),positive_anchors=(yes>0).sum(0)))
    out=pd.concat(rows)
    assert (~out.valid).sum()==5 and (out.observations==0).sum()==5 and (out.positive==0).sum()==108
    out['stratum']=np.where(~out.valid,'missing_feature',np.where(out.observations==0,'unobserved',np.where(out.positive==0,'negative_only','any_positive')))
    print('Disjoint coverage groups',out.groupby('stratum').size().to_dict())
    return out
def group(d):
    p=pd.read_csv(d/'points.csv')
    sample=p.merge(audit(),left_on=['batch','scene','i','used_seed'],right_on=['batch','scene','i','seed'],how='left',validate='many_to_one')
    assert sample.stratum.notna().all()
    save(sample[['batch','scene','i','arm','mode','seed','valid','observations','positive','anchors','positive_anchors','stratum','iou','precision','recall']],d,'coverage_points.csv')
    q=[]
    for (mode,a,s),df in sample.groupby(['mode','arm','stratum']):
        q.append(dict(mode=mode,arm=a,stratum=s,scenes=df.scene.nunique(),clicks=len(df),views=df.views.sum(),**df.groupby('scene')[['iou','precision','recall']].mean().mean().to_dict()))
    save(pd.DataFrame(q),d,'coverage.csv')
if __name__=='__main__':group(J/'baseline'if '--baseline'in sys.argv else J)
