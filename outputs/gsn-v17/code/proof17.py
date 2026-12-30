from data17 import *
def verify():
    views=[];models=[]
    for t in FIELDS:
        sam=t.startswith('sam');suffix='stim'if sam else'train'
        latest=read(Z/'train/metrics'/f'{t}_{suffix}.csv')
        ref=read(U/'feature/metrics'/(t+('_stim.csv' if sam else '_train_test.csv')))
        refs={(x['scene'],x['view']):x for x in ref if x.get('subset','train')=='train'}
        assert len(latest)==len(refs)==120
        for row in latest:
            old=refs[row['scene'],row['view']]
            cols=('image','encoder','responses','quality','n') if sam else ('weight','rgb','native','projection','grid')
            assert all(row[k]==old[k]for k in cols)
            views.append(dict(scene=row['scene'],teacher=t,view=row['view'],rgb=row['image' if sam else 'rgb'],kind='self_activation' if sam else'grid',source=row['responses' if sam else'native'],ok=True))
    dump(Z/'metrics/independence480.csv',views)
    for s in SCENES:
        a,b,tr,hold,train,ref=cameras(s)
        for t in FIELDS:
            tag=job(s,t)
            row=dict(scene=s,teacher=t)
            h,x=ply(V/f'ply/{s}/{t}.ply')
            desc=meta(X/'archive'/tag)['meta']
            expected=meta(X/'train/models'/tag);learned=meta(X/'learn/models'/tag)
            proj=meta(Z/'train/checks'/tag);own=meta(Z/'train/models'/tag)
            native=meta(Z/'bias/models'/tag)
            assert proj['scene']==s and proj['teacher']==t and own['teacher']==t and native['teacher']==t
            assert sorted(proj['views'])==sorted(train) and len(proj['train'])==15
            assert proj['feature']==desc['feature_sha']==own['feature']
            assert proj['parent']==desc['parent_sha'] and proj['geometry']==desc['geometry_sha']
            assert proj['address']==own['codes']==learned['idx']
            assert sha(np.load(X/f'compact/spread/{tag}.npz')['gain'])==own['W']
            assert np.array_equal(x[:,61:93][np.load(LIVE/s/(t+'.parent.npy'))],ply(LIVE/s/(t+'.ply'))[1][:,61:93])
            for r in proj['train']:
                v=r['view'];assert v in train and (r['scene'],r['teacher'])==(s,t)
                path=RAM/'feature'/(f'stim/{t}/{s}/{v}.npz' if t.startswith('sam') else f'grids/{t}/{s}/{v}.npy')
                assert sha(path.read_bytes())==r['source']
            row.update(activation_inputs=len(proj['train']),bias=native['delta'],inputW=own['W'])
            assert sha(x[:,61:93])==meta(V/f'ply/{s}/{t}.ply')['feature_sha']
            assert expected['feature']==desc['feature_sha'] and expected['geometry']==desc['geometry_sha']
            assert set(expected['views'])==set(train) and set(hold).isdisjoint(expected['views'])
            assert len({a['view'] for a in views if a['scene']==s and a['teacher']==t})==15
            row.update(n0=len(x),n=desc['n'],before=sha(x[:,61:93]),after=desc['feature_sha'],train=sha(np.asarray(train,'i4')),hold=sha(np.asarray(hold,'i4')),geo=desc['geometry_sha'],native_c=expected['weights']['idx'],native_W=expected['weights']['W'],learned_c=learned['idx'],learned_W=learned['W'])
            models.append(row)
    for s in SCENES:
        for k in ('before','after','native_c','native_W','learned_c','learned_W','inputW','bias'):
            assert len({r[k]for r in models if r['scene']==s})==4
    dump(Z/'metrics/independence32.csv',models)
    print('32 models, 480 training observations, independent feature/code/W, verified')
if __name__=='__main__':verify()
