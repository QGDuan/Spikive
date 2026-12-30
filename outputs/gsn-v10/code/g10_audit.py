"""Verify source purity, archived selections, held-out neural weights and compressed replay."""
from g10_eval import *
from g10_predict import model

def js(tag1,tag2):
    rows=[]
    for sc in SC:
        for t in T:
            one,a=read_ids(sc,t,tag1);two,b=read_ids(sc,t,tag2)
            assert np.array_equal(a['seeds'],b['seeds'])
            for i,(u,v)in enumerate(zip(one,two)):
                n=len(np.intersect1d(u,v,assume_unique=True))
                den=len(u)+len(v)-n
                rows.append(dict(reference=tag1,method=tag2,scene=sc,teacher=t,index=i,seed=a['seeds'][i],n1=len(u),n2=len(v),
                                 intersect=n,jaccard=n/den if den else 1.,exact=int(np.array_equal(u,v)),
                                 offline_ms=a['ms'][i],web_ms=b['ms'][i],web_cpu_ms=b['cpu_ms'][i]))
    assert len(rows)==1608
    return rows

def verify():
    cfg=json.loads((W/'release.json').read_text())
    manifest=read(W/'dictionaries/manifest.csv')
    photons={r['scene']:r for r in read(MET/'g10_surface.csv')}
    physics={r['scene']:r for r in read(MET/'g10_physics.csv')}
    bank=[];weights=[]
    for sc in SC:
        rec=[]
        for t in T:
            branch=cfg['sam']if t in ('sam1','sam2')else cfg['backbones']
            p=json.loads((W/f'proof/{sc}_{t}_release.json').read_text())
            a=json.loads((W/f'proof/{sc}_{t}_canonical.json').read_text())
            f=json.loads((H/f'ply/{sc}/{t}.json').read_text())
            assert p['teacher']==t and p['branch']==branch
            assert p['exported']==f['ply_sha']
            assert p['feature']==f['feature_sha']==a['feature']
            assert p['physical']==f['geometry_sha']==a['geometry']
            assert p['visibility']==photons[sc]['confidence_sha']
            assert physics[sc]['verified']=='True'and int(physics[sc]['semantic_columns'])==0
            assert p['decoder']==sha(model(branch,t,sc,False))
            item=next(r for r in manifest if r['scene']==sc and r['teacher']==t)
            assert item['archive']==sha((W/f'dictionaries/{sc}_{t}.zst').read_bytes())
            assert item['kind']==branch
            p['deployment']=cfg['policy']
            p['source']=item['archive']
            rec.append(p)
        for key in ['feature','dictionary','winners','local','relay','deployed_graph','physical','fields','decoder','source','exported']:
            assert len({r[key]for r in rec})==4,(sc,key)
        for key in ['surface','visibility','window']:
            assert len({r[key]for r in rec})==1,(sc,key)
        bank.extend(rec)
    write(MET/'g10_independence.csv',bank)
    for t in T:
        kind=cfg['sam']if t in ('sam1','sam2')else cfg['backbones']
        for held,test in GROUPS.items():
            p=W/kind/t/held
            stop=json.loads((p/'stop.json').read_text())
            rel=json.loads((p/'reliability.json').read_text())
            assert set(stop['test'])==set(test)
            assert set(stop['train'])==set(rel['train'])==set(SC)-set(test)
            assert rel['stop']==stop['sha256']
            weights.append(dict(teacher=t,branch=kind,held=held,test=','.join(test),train=','.join(stop['train']),
                                stop_train=stop['ntrain'],stop_validation=stop['nval'],stop_epoch=stop['epoch'],stop_bce=stop['bce'],
                                correction_train=rel['ntrain'],correction_validation=rel['nval'],correction_epoch=rel['epoch'],
                                correction_bce=rel['val_bce'],stop_sha=stop['sha256'],correction_sha=rel['sha256']))
    assert len(weights)==28
    write(MET/'g10_folds.csv',weights)

def summary():
    pairs=[(k,'W'+k)for k in ('I','S','G','Q','U','Z')if (MET/f'g10_W{k}_views.csv').exists()]
    rows=[]
    for old,new in pairs:
        items=js(old,new);rows.extend(items)
        print(old,new,len(items),'mean Jaccard',round(np.mean([i['jaccard']for i in items]),5),'ms p50',round(np.median([i['web_ms']for i in items]),3))
    write(MET/'g10_compression.csv',rows)
    ref=read(H.parent/'gsn-split/metrics/summary8.csv')
    table=[]
    for t,key in zip(T,['sam1_prompt','sam2_prompt','dinov3_native_sel','radio_native_sel']):
        for r in ref:
            if r['method']==key:table.append(dict(teacher=t,native_reference=key,**{k:r[k]for k in ('group','n','iou','precision','recall')}))
    write(MET/'g10_v8_native.csv',table)
if __name__=='__main__':
    summary()
    if 'final' in sys.argv:verify()
