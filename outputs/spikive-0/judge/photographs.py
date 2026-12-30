"""Check for identical photos across the joint-training cameras and reference views."""
from verify import T,J,M,read,ROOTS,np,pd,sha,hd,save,Path
from PIL import Image
import argparse,cv2
def main(out):
    folder=T.parent/'spikive-v33m/labels'
    plan=read(folder/'plan.json')['scenes']
    tests=pd.read_csv(folder/'audit.csv').set_index(['scene','view'])
    def thumbnail(path):
        a=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
        t=cv2.resize(a,(64,48),interpolation=cv2.INTER_AREA).astype('f4').ravel()
        t-=t.mean()
        return t/np.linalg.norm(t)
    cv2.setNumThreads(1)
    samples=[]
    def add(split,scene,view,path,digest,w,h):
        with Image.open(path)as im:
            rgb=np.asarray(im.convert('RGB'))
        assert sha(rgb)==digest and rgb.shape==(h,w,3)
        samples.append(dict(split=split,scene=scene,view=view,width=w,height=h,rgb=digest,source=path))
    for scene,cameras in plan.items():
        views=read(J.parent/'inputs'/f'{scene}.json')['cameras']
        assert [(r['view'],r['size'])for r in cameras]==[(r['view'],r['size'])for r in views]
        policy=read(M.parent/f'with-mask/{scene}/target.json')
        assert policy['frames']==sum(r['allow']for r in cameras)
        assert policy['plan']==hd(folder/'plan.json')
        for r in cameras:
            assert tests.loc[(scene,r['view']),'allow']==r['allow']
            add('joint',scene,r['view'],r['source'],r['rgb'],*r['size'])
    z=pd.concat([pd.read_csv(f/'images.csv')for f in ROOTS.values()],ignore_index=True)
    assert z.groupby(['scene','view'])[['source','rgb','width','height']].nunique().eq(1).all().all()
    for r in z.drop_duplicates(['scene','view']).itertuples(index=False):
        assert r.image_sha==hd(r.source)
        add('score',r.scene,r.view,r.source,r.rgb,r.width,r.height)
    rows=pd.DataFrame(samples)
    assert rows.groupby('split').size().to_dict()=={'joint':420,'score':260}
    assert rows.groupby('rgb').split.nunique().eq(1).all()
    assert rows.groupby(['scene','view']).size().eq(1).all()
    rows['within_split_copies']=rows.groupby('rgb').scene.transform('size')
    photos=np.stack([thumbnail(p)for p in rows.source])
    model=rows.iloc[:420]
    test=rows.iloc[420:].reset_index(drop=True)
    sim=photos[:420]@photos[420:].T
    assert sim.shape==(420,260)
    all_cams=read(T/'judge/cameras.json')
    locations=set(test.source)
    extra=np.stack([thumbnail(r['source'])for a in all_cams.values()for r in a if r['source']not in locations])
    sim_all=np.concatenate([sim,photos[:420]@extra.T],axis=1)
    assert sim_all.shape==(420,321)
    rows['reference_correlation']=np.nan
    rows['within_reconstruction_correlation']=np.nan
    rows['mask_allowed']=np.nan
    for i,row in model.iterrows():
        r=tests.loc[(row.scene,row['view'])]
        same=sim[i,test.scene.values==row.scene].max()
        rows.loc[i,'within_reconstruction_correlation']=same
        rows.loc[i,'reference_correlation']=sim[i].max()
        rows.loc[i,'mask_allowed']=int(r.allow)
        assert not r.pose and not r.samefile
        assert abs(sim_all[i].max()-r.similarity)<1.e-5 and (sim_all[i].max()<.95)==r.allow,(i,row.scene,sim_all[i].max(),r.similarity)
        assert same<.95
    print('Allowed target frames',rows.mask_allowed.sum(),'closest same reconstruction',rows.within_reconstruction_correlation.max())
    print('Near-identical actual references',int((rows.reference_correlation>=.95).sum()))
    save(rows,out,'photos.csv')
    print('Pixel-exact RGB overlap 0. Count and distinct photographs by split')
    print(rows.groupby('split').rgb.agg(['size','nunique']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=J)
    main(p.parse_args().out)
