"""Check camera partitions and MSE alignment for the two terminal colour controls."""
from audit22 import J,js,verify_seal,summary
from data15 import cameras
import argparse,pandas as pd,numpy as np
def check(scene):
    folder=J if scene=='scan97' else J/'horse'
    data=folder/'measure'
    x=pd.read_csv(data/'decomposition/dc.csv').set_index('view').sort_index()
    m=pd.read_csv(data/'Bound30'/(scene+'_sam1.csv')).set_index('view').sort_index()
    geo=pd.read_csv(data/'decomposition/frames.csv')
    geo=geo[geo.arm=='Geo'].set_index('view').sort_index()
    train,held,chosen=cameras(scene)[2:5]
    assert len(x)==(49 if scene=='scan97' else 39)
    assert x.index.is_unique and x.index.equals(m.index)
    assert x.scene.eq(scene).all() and x.teacher.eq('sam1').all()
    assert x.field.eq(js(data/'Bound30'/(scene+'_sam1.json'))['field']).all()
    assert x.split.equals(m.split)
    assert (x.psnr_learned-m.psnr).abs().max()<1.e-5
    assert (x.change-x.psnr_learned+x.psnr_initial).abs().max()<1.e-11
    assert x.identity_residual.max()<1.e-12
    assert (x.mse_change-x.power+x.alignment).abs().max()<1.e-12
    assert (x.mse_change-x.mse_learned+x.mse_initial).abs().max()<1.e-12
    assert (x.psnr_initial+10*np.log10(x.mse_initial)).abs().max()<1.e-5
    assert (x.psnr_learned+10*np.log10(x.mse_learned)).abs().max()<1.e-5
    groups={'optimized':sorted(chosen),'other_train':sorted(set(train)-set(chosen)),'held':sorted(held)}
    assert [len(k) for k in groups.values()]==[15,28 if scene=='scan97' else 18,6]
    assert len(x)==sum(map(len,groups.values()))
    assert geo.index.tolist()==groups['held']
    assert x.loc[held,'alpha'].equals(m.loc[held,'dest_alpha'])
    assert x.loc[held,'alpha'].equals(geo.loc[held,'dest_alpha'])
    assert (x.loc[held,'psnr_initial']-geo.psnr).abs().max()<1.e-5
    rows=[]
    for group,views in groups.items():
        f=x[x.split==group]
        assert f.index.tolist()==views
        rows.append(dict(scene=scene,split=group,n=len(f),improved=int((f.change>0).sum()),
            worsened=int((f.change<0).sum()),unchanged=int((f.change==0).sum()),
            **f[['psnr_initial','psnr_learned','change','power','alignment','mse_change']].mean().to_dict(),
            views=' '.join(map(str,views))))
    return rows
def verify(early=False,save=False):
    verify_seal('color.sha256')
    table=pd.DataFrame(check('scan97')+([] if early else check('horse')))
    print(table.to_string(index=False,float_format=lambda x:f'{x:.9f}'))
    if not early:summary(table,'dc',save)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--early',action='store_true')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    verify(a.early,a.save)
