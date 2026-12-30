"""Reconstruct full camera schedules and join the actual train/point budgets."""
from pathlib import Path
import csv,random,json,hashlib,zipfile
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
out=root.parents[1]
run=out.parent/'work/interactive'
adv=out/'gsn-adaptive'
a10=out/'gsn-v10/metrics';v11=out/'gsn-v11/metrics';v13=out/'gsn-v13'
def read(p):return pd.read_csv(p,encoding='utf-8-sig')
def rows(p,scene):return read(p).query('scene==@scene')
def item(a,c,v):return a[a[c].eq(v)].iloc[0]
def dims(a,w='width',h='height'):
    return '|'.join(sorted(set(f'{x}x{y}'for x,y in zip(a[w],a[h]))))
def verify(info,seq,log):
    opt=info['cfg']['training']['camera_sampler']; assert opt['type']=='planned_random' and opt['refresh_each_epoch']
    rng=random.Random(opt['seed']);order=[];start=info['start']
    while len(order)<int(log.step.iloc[-1])-start:
        values=seq.copy();rng.shuffle(values);order+=values
    order=order[:int(log.step.iloc[-1])-start]
    sha=hashlib.sha256(''.join(v+'\n'for v in order).encode()).hexdigest()
    assert sha==info['view_digest']
    assert all(int(order[i-start-1])==int(v) for i,v in zip(log.step,log.view))
    return len(set(order))
def main():
    scenes=[]; teachers=[]
    for sc in ['horse','garden','room','truck','lounge','bonsai','scan24','scan97']:
        guided=json.loads((run/f'adaptive/guided/{sc}/success.json').read_text())
        s=guided['checkpoints'][-1];assert guided['cfg']['optimization']['iterations']==s
        seq=rows(out/'gsn-online/metrics/input5_views.csv',sc).sort_values('uid')
        frames=[f'{k:04d}'for k in seq['name']]
        n=verify(guided,frames,read(adv/f'metrics/train_guided_{sc}.csv'))
        with zipfile.ZipFile(out/f'gsn-online/checkpoints/relief/{sc}.zip')as archive:
            init=json.loads(archive.read('success.json'))
        assert init['start']==0
        initlog=read(out/f'gsn-online/metrics/train_relief_{sc}.csv')
        assert verify(init,frames,initlog)==n and initlog.step.iloc[-1]==5500
        gate=json.loads((adv/f'models/{sc}_guided_temporal.json').read_text())
        pairs=rows(adv/'metrics/iteration_pairs.csv',sc)
        assert (pairs.guided_n_gs==guided['n']).all()
        photos=rows(a10/'r10_photos.csv',sc)
        train=photos[photos.hold.eq(0)]
        sup=train[train.teacher.eq(1)]
        assert len(sup)==15 and dims(train,'w','h')==dims(seq)
        controls=item(read(adv/'metrics/iteration_summary.csv'),'group',sc)
        warm=item(rows(a10/'r10_evidence.csv',sc),'method','warm')
        assert warm.offset==240 and warm.steps==1200
        orig=rows(a10/'r10_independent.csv',sc)
        current=rows(v13/'ply/index.csv',sc)
        assert len(current)==4 and current.n.nunique()==1
        q=orig.iloc[0]
        a=dict(scene=sc,web_steps=pairs.old_step.iloc[0],web_n=pairs.old_n_gs.iloc[0],guarded_rgb_wxh=dims(seq),guarded_rgb_views=n,guarded_start=guided['start'],guarded_end=s,guarded_new_steps=s-guided['start'],guarded_s=guided['sec'],guarded_n=guided['n'],guarded_probes=gate['probes'],guarded_train_usable=gate['train_usable'],guarded_time_fit_s=gate['fit_s'],guarded_sequence_sha=guided['view_digest'],relief_sequence_sha=init['view_digest'],v13_n=current.n.iloc[0],v13_initial=5500,v13_rgb_offset=warm.offset,v13_rgb_warm_steps=warm.steps,v13_last_steps=q.independent_steps,v13_semantic_substeps=q.sem_steps,v13_rgb_views_last=len(train),v13_teacher_views=len(sup),v13_hold=len(photos)-len(train),short_iou=controls.fresh if sc!='scan24' else None,control_iou=controls.control,long_delta=controls.long_delta)
        scenes.append(a)
        for t in ('sam1','sam2','dinov3','radio'):
            v=item(current,'teacher',t);g=item(orig,'teacher',t)
            assert v.geometry_sha==g.c0_61_sha and v.n==g.points
            gate=json.loads((v13/f'models/time12/{sc}_{t}.json').read_text())
            assert gate['feature_sha']==v.feature_sha
            b=item(rows(root/'solver14.csv',sc),'teacher',t)
            if t=='sam1':
                r=rows(v11/'a11_pixels.csv',sc)
                grid='|'.join(sorted(set(r.native_size)))
            elif t=='sam2':
                r=rows(a10/'r10_extract_sam2.csv',sc);r=r[r.layer.eq('native')]
                grid='32x256x256 + 256x64x64'
            elif t=='dinov3':
                r=rows(v11/'d311_frames.csv',sc);grid='|'.join(sorted(set(f'{c}x{h}x{w}'for c,h,w in zip(r.channels,r.H,r.W))))
            else:
                r=rows(v11/'r4_extract.csv',sc);grid='|'.join(sorted(set(f'{c}x{h}x{w}'for c,h,w in zip(r.channels,r.height,r.width))))
            assert set(r['view'])==set(sup['view']) and len(r)==15
            teachers.append(dict(scene=sc,teacher=t,backbone=v.backbone,projection=v.projection,teacher_grid_cxhxw=grid,views=len(r),n=v.n,feature_changed_from_geometry_training=v.feature_sha!=g.feature_sha,shared_61_sha=v.geometry_sha,feature_sha=v.feature_sha,ply_sha=v.ply_sha,receivers=gate['receivers'],train=gate['train'],valid=gate['valid'],nit=b.nit,time_fit_s=gate['time']))
    pd.DataFrame(scenes).to_csv(root/'history14_budget.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(teachers).to_csv(root/'history14_grids.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(scenes)[['scene','web_steps','web_n','guarded_rgb_views','guarded_end','guarded_n','v13_n','v13_last_steps','v13_semantic_substeps']].to_string(index=False))
    print(pd.DataFrame(teachers).groupby('teacher')['feature_changed_from_geometry_training'].sum())
if __name__=='__main__':main()
