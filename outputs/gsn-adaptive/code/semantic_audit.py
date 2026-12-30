"""Read-only semantic audit and build the public, standalone density explanation.

Run in the experiment workspace with the training PYTHONPATH. --partial accepts
a subset of the arms while training. The default requires every scene pair.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from statistics import fmean

from pathlib import Path
import numpy as np
from plyfile import PlyData
from stage import workdir,source,STEPS,OUT,RUN,REUSE
from semantic_effects import compare as decompose, same_rows

M=OUT/'metrics'
OLD=OUT.parent/'gsn-rbf-pulse'/'metrics'
SCENES=tuple(STEPS)

def load(p):
    return json.loads(p.read_text())

def data(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def save(file,rows):
    if not rows:return
    temp=file.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    temp.replace(file)

def feature_record(v):
    fields=[f'semantic_{i}' for i in range(32)]
    assert all(v.dtype[k]==np.dtype('<f4') for k in fields)
    a=np.stack([v[k] for k in fields],axis=1)
    assert np.isfinite(a).all()
    return np.ascontiguousarray(a).view('V128').reshape(-1)

def verify_features(initial,model):
    ref=PlyData.read(initial)['vertex'].data
    first=np.unique(feature_record(ref))
    v=PlyData.read(model)['vertex'].data
    final,counts=np.unique(feature_record(v),return_counts=True)
    available=np.isin(final,first,assume_unique=True)
    failed=int(counts[~available].sum())
    if failed:
        raise ValueError(f'{failed} Gaussians did not inherit a frozen vector')
    p=counts/counts.sum()
    anisotropy=np.exp(np.abs(v['scale_0'].astype('f8')-v['scale_1']))
    assert np.isfinite(anisotropy).all()
    largest=feature_record(v)==final[counts.argmax()]
    return dict(initial_n=len(ref),initial_unique=len(first),final_n=len(v),final_unique=len(final),
                outside_initial=failed,largest_family=int(counts.max()),largest_fraction=float(p.max()),
                effective_families=math.exp(-float((p*np.log(p)).sum())),
                dominant_median_axis_ratio=float(np.median(anisotropy[largest])),
                thin_count=int((anisotropy>=64).sum()),
                thin_fraction=float((anisotropy>=64).mean()))

def log_file(sc,arm):
    if arm=='control' and sc in REUSE:return OLD/f'train_{REUSE[sc]}_{sc}.csv'
    return M/f'train_{arm}_{sc}.csv'

def camera_replay(sc,arm,meta,cfg,samples,model_hash):
    # Independent replay of camera_scheduler.PlannedCameraSampler. Every
    # epoch starts from the ready cameras in scene.py's image-name order.
    setup=meta['cfg']
    plan=setup['training']['camera_sampler']
    assert plan['type']=='planned_random' and plan['refresh_each_epoch']
    assert plan['split']=='train' and not setup['model']['eval']
    assert setup['training']['test_iterations']==[] and cfg['gsn']['examples']==[]
    assert cfg['gsn']['random_seed']==plan['seed']==24
    assert Path(meta['extension']).is_relative_to(RUN/'corrected')
    assert Path(cfg['project'])==RUN/'corrected'
    root=Path(cfg['workspace'])
    images={i.stem for i in (root/'images_undistorted').glob('*.png')}
    teachers={i.stem for i in (root/'semantics').glob('*.pt')}
    names=sorted(images&teachers)
    tokens=load(OUT.parent/'gsn-lab/tokens/manifest.json')[sc]['views']
    if sc=='scan24':
        warm=setup['warm_start']
        assert sorted(map(int,names))==sorted(tokens)==sorted(warm['train'])
        assert warm['adam_moments']=='reset' and warm['original_camera_count']==49
        eval_views=set(warm['eval'])
        assert not set(warm['train'])&eval_views
        local=tokens
    else:
        assert names and set(names)==images
        views=load(RUN/'scenes'/sc/'meta.json')
        local=views['train']
        eval_views=set(views['pair'])
        if sc=='scan97':eval_views.update([1,14])
    assert len(tokens)==15 and not set(tokens)&eval_views
    assert set(tokens)<=set(local)
    start=30000 if sc=='scan24' else 0
    rng=random.Random(plan['seed'])
    replay=[]
    while len(replay)<STEPS[sc]-start:
        epoch=names[:]
        rng.shuffle(epoch)
        replay.extend(epoch)
    replay=replay[:STEPS[sc]-start]
    mismatch=sum(int(replay[t-start-1])!=v for t,v in samples.items())
    assert mismatch==0,(sc,arm,'different camera from replay')
    replay_hash=hashlib.sha256(''.join(f'{x}\n' for x in replay).encode()).hexdigest()
    if meta.get('view_digest'):assert meta['view_digest']==replay_hash
    geom=sorted(set(map(int,replay))&eval_views)
    joint=sorted(set(local)&eval_views)
    done=source(sc,arm)/'DONE'
    if done.exists():
        manifest=load(done)
        assert manifest['model_sha256']==model_hash
        assert manifest['initial_sha256']==meta['init_sha256']
        assert manifest['local_views']==len(local) and manifest['token_views']==15
        assert digest(done.parent/'tokens.bin')==manifest['token_sha256']
        with np.load(done.parent/'data/observations.npz') as obs:
            assert obs['views'].tolist()==local
        with np.load(done.parent/'hypotheses.npz') as ix:
            assert [local[j] for j in ix['idx']]==tokens
    opt=setup['optimization']
    assert opt['iterations']==STEPS[sc]
    assert opt['snn_sh_weights_lr']==opt['snn_thresholds_lr']==0
    comparable=json.loads(json.dumps(setup))
    for k in ['model_path']:comparable.pop(k)
    release=comparable['training']['memory'].pop('release_camera_cache_after_iter')
    training_id=hashlib.sha256(json.dumps(comparable,sort_keys=True).encode()).hexdigest()
    return dict(trajectory_samples=len(samples),replay_disagreements=mismatch,
                replay_sha256=replay_hash,training_sha256=training_id,
                contacts_crosschecked=int(done.exists()),release_cache=int(release),
                geometry_views=len(names),evidence_views=len(local),token_views=len(tokens),
                tested_views=sorted(eval_views),overlap_geometry=geom,
                overlap_evidence=joint,overlap_tokens=[])

def verify_arm(sc,arm):
    root=workdir(sc,arm)
    legacy=arm=='control' and sc in REUSE
    if not legacy and not (root/'success.json').is_file():return
    cfg=load(root/'config.json')
    initial=Path(cfg['workspace'])/'points3d_with_features.ply'
    model=root/f'gs_model/gs_{STEPS[sc]}.ply'
    meta=load(root/('training.json' if legacy else 'success.json'))
    assert STEPS[sc] in meta['checkpoints']
    init_hash=digest(initial);model_hash=digest(model)
    assert init_hash==meta['init_sha256']
    if not legacy:
        assert model_hash==meta['model_sha256']
    log=data(log_file(sc,arm))
    samples={int(r.get('step',r.get('iteration'))):int(r['view']) for r in log}
    assert max(samples)==STEPS[sc]
    if sc=='scan24':
        assert not set((23,43))&set(samples.values())
        assert meta['cfg']['warm_start']['channels_equal']==110
    caps=sum(int(r.get('paused_growth',0)) for r in log)
    peak=max(int(r.get('gs',r.get('n'))) for r in log)
    if legacy:assert peak<480000
    camera=camera_replay(sc,arm,meta,cfg,samples,model_hash)
    row=dict(scene=sc,arm=arm,step=STEPS[sc],start=30000 if sc=='scan24' else 0,
             reused=int(legacy),initial_sha256=init_hash,model_sha256=model_hash,
             view_sha256=meta.get('view_digest',''),paused_events=caps,peak_logged=peak,**camera,
             **verify_features(initial,model))
    if not legacy:assert row['final_n']==meta['n']
    if arm in ('guided','anchored'):
        growth=data(M/(f'density_{sc}.csv' if arm=='guided' else f'density_anchored_{sc}.csv'))
        assert len(growth)==meta['guidance']['events']
        sums={k:sum(int(r[k]) for r in growth) for k in (
            'budget','selected','promoted','demoted','old_thin','new_thin','clones')}
        assert all(meta['guidance'][k]==v for k,v in sums.items())
        for r in growth:
            assert int(r['selected'])<=int(r['budget'])
            assert int(r['budget'])-int(r['demoted'])+int(r['promoted'])==int(r['selected'])
        mean=lambda x,y:sum(float(r[x])*int(r[y]) for r in growth)/max(1,sums[y])
        row.update(events=len(growth),**sums,
                   original_mean_score=mean('priority_original','budget'),
                   selected_mean_score=mean('priority_accepted','selected'))
    else:
        row.update({k:'' for k in ('events','budget','selected','promoted','demoted','old_thin',
                                    'new_thin','clones','original_mean_score','selected_mean_score')})
    return row,samples

def verify_anchor(details):
    item=verify_arm('scan24','anchored')
    if item is None:return
    row,_=item
    base=next(x for x in details if x['scene']=='scan24' and x['arm']=='control')
    for field in ['initial_sha256','view_sha256','step','start','geometry_views','evidence_views']:
        assert row[field]==base[field]
    meta=load(workdir('scan24','anchored')/'success.json')
    spec=meta['anchor_spec']
    original=load(workdir('scan24','control')/'success.json')
    warm=meta['cfg']['warm_start']
    assert warm==original['cfg']['warm_start']
    ids=set(meta['anchor_views'])
    assert len(ids)==32 and ids==set(range(49))-set(warm['train'])-set(warm['eval'])
    path=data(M/'semantic_anchor24.csv')
    schedule=[int(v['view']) for v in path]
    assert len(path)==meta['auxiliary_calls']==5000//spec['stride']==1250
    assert {int(v['iteration']) for v in path}==set(range(30004,35001,4))
    assert set(schedule)==ids
    assert hashlib.sha256(bytes(schedule)).hexdigest()==meta['anchor_plan_sha256']
    assert all(math.isfinite(float(v[k])) for v in path for k in ('rgb_l1','alpha_l1'))
    assert row['events']==40
    save(M/'semantic_anchor_audit.csv',[{**row,'teacher_views':len(ids),'auxiliary_calls':len(path),
         'mean_rgb_l1':fmean(float(v['rgb_l1']) for v in path),
         'mean_alpha_l1':fmean(float(v['alpha_l1']) for v in path)}])
    print('Anchored model verified separately',row['final_n'],'Gaussians,',len(path),'auxiliary renders')
    return row

def photo_summary(details,anchor):
    file=M/'semantic_scan24_psnr.csv'
    if not file.is_file():return []
    scores=data(file)
    digests={x['arm']:x['model_sha256'] for x in details if x['scene']=='scan24'}
    digests['old']=load(M/'semantic_scan24_teacher.json')['source_sha256']
    if anchor:digests['anchored']=anchor['model_sha256']
    table=[]
    for arm in ('old','control','guided','anchored'):
        batch=[r for r in scores if r['arm']==arm]
        if not batch:continue
        train=[r for r in batch if r['subset']=='train']
        test=[r for r in batch if r['subset']=='eval']
        assert set(int(r['view']) for r in test)=={23,43}
        assert len(test)==2 and len(train)==15
        if 'model_sha256' in batch[0]:
            assert all(r['model_sha256']==digests[arm] for r in batch)
        mean=lambda rows,k:fmean(float(r[k]) for r in rows)
        psnr_by_view={int(r['view']):float(r['psnr']) for r in test}
        scene=M/f'results_{arm}_scan24.csv'
        iou=None
        if scene.exists():
            matches=same_rows(data(scene),'scan24',arm)
            assert len(matches)==32
            assert all(abs(float(x['psnr'])-psnr_by_view[int(x['view'])])<.002 for x in matches.values())
            iou=mean(matches.values(),'iou')
        table.append(dict(arm=arm,n=int(test[0]['n']),train=mean(train,'psnr'),tested=mean(test,'psnr'),
                          view23=psnr_by_view[23],view43=psnr_by_view[43],
                          window_psnr=mean(test,'window_psnr'),other_psnr=mean(test,'other_psnr'),
                          alpha_delta=mean(test,'mean_abs_alpha_delta'),
                          window_error_share=mean(test,'window_error_share'),
                          alpha_area=mean(test,'alpha_change_gt_005_fraction'),
                          alpha_error_share=mean(test,'alpha_change_gt_005_error_share'),iou=iou))
    save(M/'semantic_scan24_summary.csv',table)
    return table

def compare(sc,arms):
    (x,ls),(y,rs)=arms['control'],arms['guided']
    assert x['initial_sha256']==y['initial_sha256'] and x['step']==y['step']
    for k in ('training_sha256','replay_sha256','geometry_views','evidence_views',
              'token_views','tested_views','overlap_geometry','overlap_evidence','overlap_tokens'):
        assert x[k]==y[k],(sc,k)
    common=sorted(set(ls)&set(rs))
    assert common
    diff=sum(ls[t]!=rs[t] for t in common)
    if diff:raise ValueError(f'{sc}: camera log mismatch')
    full=bool(x['view_sha256'] and y['view_sha256'])
    if full:assert x['view_sha256']==y['view_sha256']
    z=dict(scene=sc,start=x['start'],step=x['step'],camera_samples=len(common),
           camera_disagreements=diff,trajectory_check=('digest' if full else 'logged_samples'))
    for k in ('geometry_views','evidence_views','token_views','tested_views','overlap_geometry',
              'overlap_evidence','overlap_tokens'):
        z[k]=x[k]
    z.update(cache_release_changed=int(x['release_cache']!=y['release_cache']),
             control_cameras_checked=x['trajectory_samples'],
             guided_cameras_checked=y['trajectory_samples'])
    for k in ('final_n','final_unique','effective_families','largest_family','largest_fraction',
              'dominant_median_axis_ratio','thin_fraction','outside_initial','paused_events'):
        z['control_'+k]=x[k];z['guided_'+k]=y[k]
    z.update({k:y[k] for k in ('events','budget','selected','promoted','demoted','old_thin','new_thin',
                              'original_mean_score','selected_mean_score')})
    return z

def create_html(pairs,effects,photo):
    history={}
    for p in pairs:
        name=p['scene']
        events=data(M/f'density_{name}.csv')
        keys=('iteration','points','budget','promoted','priority_original','priority_accepted',
              'max_family','unique_semantic','cameras','new_thin','old_thin','supported')
        history[name]=[{k:round(float(r[k]),5) for k in keys} for r in events]
    tpl=Path(__file__).with_name('semantic_template.html')
    if not tpl.exists():return
    plot_keys=('scene','scope','size','n','iou_control','iou_guided','delta_iou',
               'coverage_effect','signal_effect','spill_effect')
    series=[{k:x[k] for k in plot_keys} for x in effects]
    diagnostic=M/'semantic_scan24_sh.json'
    sh=load(diagnostic) if diagnostic.exists() else None
    raw=json.dumps(dict(pairs=pairs,history=history,effects=series,photo=photo,sh=sh),
                   separators=(',',':'),allow_nan=False)
    out=OUT/'semantic.html'
    temp=out.with_suffix('.html.tmp')
    rendered=tpl.read_text().replace('__SEMANTIC_INPUTS__',raw)
    forbidden=('/home/','file://','localhost','127.0.0.1','__SEMANTIC_INPUTS__',
               '↑','↓','←','→','↗')
    if any(x in rendered for x in forbidden):
        raise ValueError('Unexpected private path, symbol or unexpanded placeholder in public HTML')
    if Path.home().name not in ('root','user') and len(Path.home().name)>=5:
        assert Path.home().name not in rendered
    assert 'index.html?report=1' in rendered
    temp.write_text(rendered)
    temp.replace(out)

def run(partial=False):
    details=[];pairs=[];incomplete=[]
    for sc in SCENES:
        arms={}
        for arm in ('control','guided'):
            info=verify_arm(sc,arm)
            if info is None:
                incomplete.append(f'{sc}/{arm}')
                continue
            arms[arm]=info
            row=info[0]
            details.append(row)
            print(sc,arm,row['final_n'],row['final_unique'],row['largest_family'],row['outside_initial'],flush=True)
        if len(arms)==2:pairs.append(compare(sc,arms))
    if incomplete and not partial:
        raise RuntimeError(f'Incomplete runs: {incomplete}')
    save(M/'semantic_summary.csv',details)
    save(M/'semantic_pairs.csv',pairs)
    effects,terms=decompose(M,pairs,data)
    save(M/'semantic_effects.csv',effects)
    save(M/'semantic_effects_detail.csv',terms)
    anchor=verify_anchor(details)
    photo=photo_summary(details,anchor)
    if pairs:create_html(pairs,effects,photo)
    print('Matched same-beat projections:',len(terms),flush=True)
    print('Audit:',len(details),'runs',len(pairs),'pairs',sum(r['final_n'] for r in details),'final Gaussians',flush=True)
    return len(pairs)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    run(args.partial)
