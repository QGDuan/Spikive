"""Bit-by-bit checks of each 3D set and all reference/visible/projection records."""
from pack import *
from contextlib import ExitStack
T=J.parents[1]/'spikive-v33'
ROOTS={'main':T/'judge','confirm':T/'judge/confirm','clock':T/'timejudge'}
CACHE=M.parents[0]/'judge'
def count(a):return int(np.unpackbits(a).sum())
def array(x):
    z=np.ascontiguousarray(x)
    assert z.dtype==np.uint8
    return z
def main():
    x=pd.read_csv(J/'trial/views.csv',keep_default_na=False)
    phases=pd.read_csv(J/'replay.csv')
    assert len(phases)==465 and len(x)==3738
    change=[];verified=0
    for scene,g in x.groupby('scene'):
        with np.load(M/f'trial/{scene}.npz')as preds,np.load(CACHE/f'trial/{scene}.npz')as archive:
            for batch,w in g.groupby('batch'):
                z=phases[(phases.scene==scene)&(phases.batch==batch)].set_index('i')
                with np.load(M/f'packed/{batch}/{scene}.npz')as src:sets={k:src[k]for k in src.files}
                for angle,y in w.groupby('view'):
                    with np.load(ROOTS[batch]/f'references/{scene}_{angle}.npz')as bank:
                        for i,p in y.groupby('i'):
                            r=p.iloc[0];truth=array(bank[f'{r.x}_{r.y}'][r.k])
                            assert sha(truth)==r.ref and count(truth)==r.area
                            cov=array(preds[r.visible]);assert sha(cov)==r.visible
                            masks={}
                            for b in p.itertuples(index=False):
                                md=b.arm;bits=array(sets[md][i])
                                assert sha(bits)==b.member and count(bits)==b.selected==z.loc[i,md]
                                assert bits[b.seed//8]&(128>>(b.seed%8))
                                mask=array(preds[b.mask]);assert sha(mask)==b.mask
                                assert not (mask&~cov).any() and mask.size==(r.width*r.height+7)//8
                                if md=='full':assert np.array_equal(mask,archive[b.mask])
                                assert count(mask&truth)==b.tp and count(mask&~truth)==b.fp and count(~mask&truth)==b.fn
                                assert abs(b.iou-b.tp/max(1,b.tp+b.fp+b.fn))<1.e-12
                                verified+=1
                                masks[md]=mask
                            for hi,lo in [('full','first'),('rho0','first'),('full','rho0')]:
                                add=masks[hi]&~masks[lo];rem=masks[lo]&~masks[hi]
                                assert not rem.any()
                                gain=count(add&truth);cost=count(add&~truth)
                                change.append(dict(batch=batch,scene=scene,i=i,view=angle,source=int(r.source),size=r['size'],arm=hi,baseline=lo,tp_added=gain,fp_added=cost,changed=int(gain+cost>0)))
    assert verified==3738
    q=pd.DataFrame(change)
    q.to_csv(J/'pixel_change.csv',index=False,encoding='utf-8-sig')
    print('Verified',verified,'view/setting pairs. All intervention masks nested in this sample.')
    print(q[(q.source==0)].groupby(['arm','baseline'])[['tp_added','fp_added','changed']].sum().to_string())
if __name__=='__main__':main()
