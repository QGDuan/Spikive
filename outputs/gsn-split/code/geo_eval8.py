"""Geometry-only counterfactual, then a new physical ray pick on each trained geometry.

source code/env8.sh
"$py" -B -u code/geo_eval8.py sam1_split sam1_refine sam1_refine_native --available
"$py" -B -u code/geo_eval8.py --summary

Run geo_eval8_ray.py once, then use no tags for the 4 teacher x 5 decoder
panel including cascade and its two weighted pick controls. A method/scene commits
only after RGB and all its own matched geometries have scored every view.
Only non-densified geometries in the relief vertex order are admissible.
The graph, dictionary, features, candidate gate and stop gate remain fixed.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

import audit8 as A
from audit8 import HOME,PRED,SCENES,TMP,eval6,require
import stat8

SOURCE=PRED.parent/'geo'
OUT=HOME/'geo_eval'
MET=HOME/'metrics'
MODES=('fixed','repick')
TEACHERS=('sam1','sam2','dinov3','radio')
DEFAULT=tuple(t+'_'+s for s in ('split','native','refine','refine_native','cascade')for t in TEACHERS)
FIELDS={'xyz':'_xyz','scale':'_scaling','quat':'_rotation','dc':'_features_dc'}
VERSION=1


def spec(tag):
    t,_,s=tag.partition('_')
    require(t in TEACHERS and s in ('split','native','refine','refine_native','cascade'),f'Unknown geometry case {tag}')
    if s=='cascade':return t,False,HOME/'models'/tag
    arm=t+('_refine'if s.startswith('refine')else '')
    native=s.endswith('native')
    weights=HOME/'models'/(arm+('_native'if native else ''))
    return arm,native,weights


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def matched(tag):
    arm=spec(tag)[0]
    return ('rgb',arm.replace('_refine','_input'),arm)if arm.endswith('_refine')else ('rgb',arm)


def modes_for(tag):
    return MODES+('support','consensus')if tag.endswith('_cascade')else MODES


def runfile(sc,g,kind):
    return HOME/f'render/runs/{g}/{sc}_{kind}.csv'


def signature(sc,tag):
    arm,_,weights=spec(tag)
    paths={'rgb':SOURCE/f'rgb/{sc}.npz','teacher':SOURCE/f'{arm}/{sc}.npz','ids':PRED/f'{tag}/{sc}.npz',
           'gate':weights/'stop.bin','selector':weights/'selector.bin','scene_meta':weights/f'surface_{sc}.json',
           'selector_meta':weights/'selector.json','gate_meta':weights/'stop.json'}
    if arm.endswith('_refine'):paths['preprocess']=SOURCE/f'{matched(tag)[1]}/{sc}.npz'
    if tag.endswith('_cascade'):
        paths.update(selector=HOME/f'models/{arm}/selector.bin',selector_meta=HOME/f'models/{arm}/selector.json',
                     prior=A.V6/'code/ray6.py',ray_code=HOME/'code/geo_eval8_ray.py')
    for g in matched(tag):
        for kind in ('views','checks'):paths[g+'_'+kind]=runfile(sc,g,kind)
    if not all(f.is_file()for f in paths.values()):return None
    return dict(version=VERSION,scene=sc,method=tag,arm=arm,protocol=A.protocol(sc),
                **{k:A.digest(f)for k,f in paths.items()})


def current(sc,tag,sig=None):
    dst=OUT/tag
    try:
        obj=json.loads((dst/f'{sc}.json').read_text())
        raw=obj['input']
        return (raw['method']==tag and raw['scene']==sc and raw['arm']==spec(tag)[0]and raw['version']==VERSION
                and raw['protocol']==A.protocol(sc)and(sig is None or raw==sig)
                and A.digest(dst/f'{sc}.csv')==obj['csv'])
    except (OSError,KeyError,ValueError,TypeError):return False


def load_geometry(sc,arm,n):
    with np.load(SOURCE/f'{arm}/{sc}.npz',allow_pickle=False)as z:
        shape={'xyz':(n,3),'scale':(n,2),'quat':(n,4),'dc':(n,1,3)}
        for f,target in [('scene',sc),('arm',arm)]:
            if f in z:require(str(z[f].item())==target,f'geometry label mismatch {sc}/{arm}/{f}')
        out={k:np.ascontiguousarray(z[k])for k in FIELDS}
        for k,a in out.items():
            require(a.shape==shape[k] and a.dtype==np.float32 and np.isfinite(a).all(),
                    f'{arm}/{sc}: invalid {k} {a.shape} {a.dtype}')
        require(np.min(np.linalg.norm(out['quat'],axis=1))>0,'degenerate quaternion')
    return out


def geometry(m):
    return {k:getattr(m,v).detach().cpu().numpy().copy()for k,v in FIELDS.items()}


def install(m,data):
    import torch
    for name,field in FIELDS.items():
        v=getattr(m,field)
        require(v.shape==data[name].shape,f'shape drift in {field}')
        v.copy_(torch.from_numpy(data[name]))
    require(all(np.array_equal(x,data[k]) for k,x in geometry(m).items()),'device geometry drift')


def picks(fun,views,data,opacity,queries):
    # Duplicate dtu_scene.inputs' float64 rotations and log-scale activation,
    # then use the original full-resolution winner renderer. The pixel score
    # itself uses CUDA 2DGS and is never computed from this nearest-hit map.
    from scipy.spatial.transform import Rotation
    import observations as ob
    import dtu_scene
    source=Path(dtu_scene.__file__)
    # CPU ray winners are invariant to which decoder is being compared.
    # Bind cache entries to every input to the full-resolution CPU rasterizer.
    camera={k:[v[:3],*[sha(z)for z in v[3:]]] for k,v in views.items()if k in {q['src']for q in queries}}
    stamp=dict(queries=queries,camera=camera,opacity=sha(opacity),cpu=A.digest(source),
               raster=A.digest(source.with_name('hits.cpp')),**{k:sha(data[k])for k in ('xyz','scale','quat')})
    h=hashlib.sha256(json.dumps(stamp,sort_keys=True).encode()).hexdigest()
    path=TMP/'geo-picks'/(h+'.json')
    if path.exists():
        cache=json.loads(path.read_text())
        rays=np.array(cache['rays'],'i4')
        require(cache['input']==h and cache['sha256']==sha(rays)and len(rays)==len(queries),'invalid pick cache')
        return rays
    q=data['quat'][:,[1,2,3,0]]
    axes=Rotation.from_quat(q).as_matrix()[:,:,:2]*np.exp(data['scale'].astype(float))[:,None,:]
    require(np.isfinite(axes).all(),'invalid surfel support')
    scene=(data['xyz'],axes,opacity)
    rays=np.full(len(queries),-2,'i4')
    for v in sorted({x['src']for x in queries}):
        ids,_,_=ob.render(fun,scene,views[v],1,False)
        for i,r in enumerate(queries):
            if v==r['src']:rays[i]=ids[r['y'],r['x']]
    require(rays.min()>=-1 and rays.max()<len(opacity),'invalid ray index')
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(dict(input=h,rays=rays.tolist(),sha256=sha(rays))))
    tmp.replace(path)
    return rays


def selections(sc,tag,qs,seeds,n):
    # Always regenerate the original selection as a positive control. Evaluate
    # repeated integer seeds once, with exactly the single-click predict8 path.
    import predict8 as p
    arm,native,dest=spec(tag)
    expected=eval6.unpack_predictions(PRED/f'{tag}/{sc}.npz',len(qs))
    require(set(expected)=={tag},f'{tag}/{sc}: unexpected methods')
    fixed=eval6.checked_predictions(expected,qs,n)[tag]
    z=p.open_scene(sc,arm,native)
    meta=json.loads((dest/f'surface_{sc}.json').read_text())
    proof=dict(scene=sc,semantics=z.frozen_sha,graph=p.j.digest(z.p.remote),tokens=p.j.digest(z.p.buf),
               surface=p.j.digest(z.surface),window=p.j.digest(z.p.model[0]))
    require(z.n==n and all(v==meta[k]for k,v in proof.items()),f'{tag}/{sc}: graph or feature drift')
    cascade=tag.endswith('_cascade')
    prior=HOME/'models'/arm if cascade else dest
    for stem,where in (('stop',dest),('selector',prior)):
        require(A.digest(where/(stem+'.bin'))==json.loads((where/(stem+'.json')).read_text())['sha256'],
                f'{tag}/{sc}: {stem} checksum')
    stop=np.fromfile(dest/'stop.bin','<f4')
    require(stop.size==417 and np.isfinite(stop).all(),'invalid stop gate')
    if cascade:
        from anchor8 import Anchor
        from geo_eval8_ray import policies
        require(meta['selector']==A.digest(prior/'selector.bin'),'cascade selector mismatch')
        z.prompts=Anchor(z,prior,True)
    else:z.prompts=p.Selector(z,dest)
    z.params['joint']=stop
    memo={}
    def decode(seed):
        s=int(seed)
        if s not in memo:
            ids=z.clicks([s],'observed',1)[0]
            require((s<0 and not len(ids))or (s>=0 and len(ids)and ids[0]==s),'seed changed')
            memo[s]=ids
        return memo[s]
    for k,q in enumerate(qs):
        require(np.array_equal(decode(q['seed']),fixed[k]),f'{tag}/{sc}: ordered ID replay failed on {k}')
    results={}
    for g in matched(tag):
        repicked=[decode(s)for s in seeds[g]]
        custom=[dict(q,seed=int(s)) for q,s in zip(qs,seeds[g])]
        repicked=eval6.checked_predictions({tag:repicked},custom,n)[tag]
        results[g]=dict(fixed=fixed,repick=repicked)
        if cascade:
            for mode,proposals in policies(sc,g,z.f,seeds[g]).items():
                candidates=[decode(s)for s in proposals]
                prompts=[dict(q,seed=int(s)) for q,s in zip(qs,proposals)]
                results[g][mode]=eval6.checked_predictions({tag:candidates},prompts,n)[tag]
    require(z.frozen_sha==p.j.digest(z.f.f)and not z.f.f.flags.writeable,'teacher features changed')
    z.prompts=None
    del z
    gc.collect()
    return results,proof


def projections(R,labels,qs,choices,expected=None):
    """Pack up to three distinct mask reads into one CUDA render per camera.

    Grouping arbitrary masks by camera is exact since color is overridden and
    only visibility depends on geometry. Keep boolean pixel counts on device.
    """
    import torch
    jobs=defaultdict(dict)
    info={};out={};masks={}
    for i,q in enumerate(qs):
        idx=q['idx']
        for v,(gt,neg) in labels[idx][-1].items():
            key=(idx,v)
            if key not in masks:
                masks[key]=(torch.as_tensor(gt,device='cuda'),None if neg is None else torch.as_tensor(neg,device='cuda'),int(gt.sum()))
            for method,ids in choices.items():
                hits=ids[i];h=sha(hits)
                jobs[v].setdefault((idx,h),hits)
                info[method,i,v]=idx,h
    coverage={}
    for v,items in jobs.items():
        queue=list(items.items())
        packets=[];metrics=[]
        for pos in range(0,len(queue),3):
            pack=queue[pos:pos+3]
            R.rgb.zero_()
            for c,(_,ids)in enumerate(pack):
                R.rgb[torch.as_tensor(ids,dtype=torch.long,device='cuda'),c]=1.
            frame=R.render(R.camera(v),R.m,R.pipe,R.bg,override_color=R.rgb)
            alpha=frame['rend_alpha'][0]
            if expected is not None and not pos:
                require(sha(alpha.cpu().numpy())==expected[v],f'reloaded alpha drift in view {v}')
            ok=torch.isfinite(alpha).all()
            for c,((idx,h),_) in enumerate(pack):
                gt,neg,actual=masks[idx,v]
                raw=frame['render'][c]
                pixels=raw>=.5
                hit=(pixels & gt).sum()
                false=(pixels&neg).sum()if neg is not None else hit.new_zeros(())
                if (idx,v)not in coverage:
                    coverage[idx,v]=((alpha>=.5) & gt).sum()
                packets.append((idx,h,actual,neg is not None))
                metrics.append(torch.stack([hit,pixels.sum(),false,coverage[idx,v],ok&torch.isfinite(raw).all()]))
            del frame
        stats=torch.stack(metrics).cpu().numpy()
        for (idx,h,actual,dtu),(hit,count,bleed,cov,ok)in zip(packets,stats):
            require(ok and actual>0,'invalid CUDA output')
            hit,count,bleed,cov=map(int,(hit,count,bleed,cov))
            out[idx,h,v]=dict(iou=hit/(count+actual-hit),precision=hit/max(1,count),recall=hit/actual,
                              px=count,gt_px=actual,fp=count-hit,fn=actual-hit,
                              coverage=cov/actual,bleed=bleed if dtu else '')
    return {(m,i,v):out[idx,h,v]for (m,i,v),(idx,h)in info.items()}


def scene(sc,tags,fun,S,tmp,decode_workers=1):
    from scipy.special import expit
    import torch
    start=time.monotonic()
    qs=eval6.tasks(sc)
    meta=eval6._prepare(sc,tmp,qs)
    R=S.Renderer(tmp)
    import non_diff_mechanism
    require(str(S.RUN/"corrected") in non_diff_mechanism._C.__file__,f"wrong rasterizer {non_diff_mechanism._C.__file__}")
    m=R.m;n=len(R.rgb)
    require(n==meta['n']and sha(m._semantic.cpu().numpy())==meta['feature_sha256'],'original PLY drift')
    opacity=m._opacity.detach().cpu().numpy().copy()
    semantic=sha(m._semantic.cpu().numpy())
    strength=expit(opacity.ravel().astype(float))
    original=geometry(m)
    old=np.array([q['seed']for q in qs],'i4')
    require(np.array_equal(picks(fun,R.v,original,strength,qs),old),f'{sc} original picks mismatch')
    arms=list(dict.fromkeys(g for t in tags for g in matched(t)))
    seeds={};fields={};changed={};alphas={};train={}
    def read_arm(arm):
        data=load_geometry(sc,arm,n)
        alpha=eval6.read_csv(runfile(sc,arm,'views'))
        [check]=eval6.read_csv(runfile(sc,arm,'checks'))
        require(all(r['scene']==sc and r['method']==arm for r in [*alpha,check]),'mislabeled training output')
        require(int(check['n'])==n and check['sh_rest_opacity_snn_frozen']=='True'
                and check['initial_feature_sha256']==check['final_feature_sha256'],'training invariants')
        alphas[arm]={int(r['view']):r['end_alpha_sha256']for r in alpha}
        train[arm]=check
        seeds[arm]=picks(fun,R.v,data,strength,qs)
        changed[arm]=int((seeds[arm]!=old).sum())
        fields[arm]={k:sha(x)for k,x in data.items()}
    with ThreadPoolExecutor(max_workers=3)as pool:list(pool.map(read_arm,arms))
    require(len({(r['steps'],r['order_sha256'],r['kernel_sha256'])for r in train.values()})==1,
            'training duration, camera sequence or kernel changed')
    print('verified rays',sc,len(qs),changed,flush=True)
    by_arm=defaultdict(dict);evidence={}
    def decode_tag(tag):
        with torch.no_grad():
            return selections(sc,tag,qs,seeds,n)
    # CPU-only decoders own their graph, feature bank and click workspace.
    # No concurrent GPU submissions or shared mutable decoder objects.
    with ThreadPoolExecutor(max_workers=decode_workers)as pool:
        for tag,(pred,proof)in zip(tags,pool.map(decode_tag,tags)):
            evidence[tag]=proof
            for arm,modes in pred.items():
                for mode,sets in modes.items():by_arm[arm][tag,mode]=sets
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
    ref=A.reference(sc)
    # GPU positive control uses every source and cross-view projection in the
    # original protocol. A single existing method is sufficient for this check.
    path=next((t for t in tags if A.valid(HOME/'eval'/t,sc,PRED/f'{t}/{sc}.npz')),None)
    if path:
        original_rows=A.check_rows(sc,path,eval6.read_csv(HOME/f'eval/{path}/{sc}.csv'))
        ctrl=projections(R,labels,qs,{'check':by_arm['rgb'][path,'fixed']})
    else:
        # Incremental runs may have prediction files before their main summary.
        # Still compare against a fully scored and hashed control selection.
        path='live_base'
        require(A.valid(HOME/'eval'/path,sc,PRED/f'{path}/{sc}.npz'),'missing source control')
        original_rows=A.check_rows(sc,path,eval6.read_csv(HOME/f'eval/{path}/{sc}.csv'))
        control=eval6.unpack_predictions(PRED/f'{path}/{sc}.npz',len(qs))[path]
        ctrl=projections(R,labels,qs,{'check':control})
    for (_,i,v),p in ctrl.items():
        r=original_rows[A.key(dict(qs[i],view=v))]
        require(all(str(r[k])==str(value)for k,value in p.items()),f'{sc}/{path} relief raster mismatch')
    print('verified controls',sc,path,round(time.monotonic()-start,1),'s',flush=True)
    rows=defaultdict(list)
    for arm,choices in by_arm.items():
        data=load_geometry(sc,arm,n)
        require(fields[arm]=={k:sha(x)for k,x in data.items()},'changed geometry during evaluation')
        install(m,data)
        scores=projections(R,labels,qs,choices,alphas[arm])
        for ((tag,mode),i,v),stats in scores.items():
            q=qs[i];s=int(seeds[arm][i]);ids=choices[tag,mode][i]
            k=A.key(dict(q,view=v));refrow=ref[k]
            require(stats['gt_px']==int(refrow['gt_px']),'ground-truth pixel count changed')
            rows[tag].append(dict(q,method=tag,geometry=arm,mode=mode,view=v,source=v==q['src'],
                              size=refrow['size'],name=refrow['name'],env=refrow['env'],
                              picked=s,changed=int(q['seed']!=s),used_seed=int(ids[0])if len(ids)else -1,
                              sha256=sha(ids),n=len(ids),**stats))
        require(np.array_equal(opacity,m._opacity.cpu().numpy())and semantic==sha(m._semantic.cpu().numpy()),
                'non-geometric parameters changed')
    for tag,sig in tags.items():
        arm=spec(tag)[0]
        require(sig==signature(sc,tag),'source changed during evaluation')
        require(len(rows[tag])==len(modes_for(tag))*len(matched(tag))*len(ref),f'{sc}/{tag}: missing rows')
        dst=OUT/tag
        (dst/f'{sc}.json').unlink(missing_ok=True)
        A.save_csv(dst/f'{sc}.csv',rows[tag])
        obj=dict(input=sig,csv=A.digest(dst/f'{sc}.csv'),checks=evidence[tag],control=path,
                 original=sha(old),relief_sha256=meta['model_sha256'],queries=len(qs),projections=len(ref),n=n,
                 picks={g:sha(seeds[g])for g in matched(tag)},geometry={g:fields[g]for g in matched(tag)})
        A.save_json(dst/f'{sc}.json',obj)
    print('projected',sc,len(tags),'methods',sum(map(len,rows.values())),'rows',round(time.monotonic()-start,1),'s',flush=True)


def ray_check(scenes,prepare=False):
    """CPU-only check of full-resolution picks, independent of learned weights."""
    from scipy.special import expit
    from dtu_scene import config,inputs
    from plyfile import PlyData
    import observations as ob
    stats=[]
    with tempfile.TemporaryDirectory(dir=TMP)as temp:
        path=Path(temp)
        fun=ob.build(path)
        for sc in scenes:
            qs=eval6.tasks(sc)
            meta=eval6._prepare(sc,path,qs)
            c=config(path/'config.json')
            _,f,v=inputs(c)
            views={int(Path(x[0]).stem):x for x in v}
            a=PlyData.read(str(c['workspace']/c['model']))['vertex'].data
            def read(keys):return np.stack([a[k]for k in keys],axis=1)
            d=dict(xyz=read('xyz'),scale=read(['scale_0','scale_1']),quat=read(['rot_'+str(i)for i in range(4)]))
            op=expit(a['opacity'].astype(float))
            require(len(a)==meta['n']and sha(f)==meta['feature_sha256'],'archive changed')
            old=np.array([r['seed']for r in qs],'i4')
            seeds=picks(fun,views,d,op,qs)
            require(np.array_equal(old,seeds),f'{sc} pick mismatch')
            stats.append(dict(scene=sc,n=len(a),queries=len(qs),exact=int((old==seeds).sum()),sha256=sha(seeds)))
            print('original ray pick',sc,len(qs),'exact',flush=True)
            if prepare:
                def one(g):
                    data=load_geometry(sc,g,len(a))
                    new=picks(fun,views,data,op,qs)
                    return g,int((new!=old).sum())
                gs=sorted(g.name for g in SOURCE.iterdir()if (g/f'{sc}.npz').is_file())
                with ThreadPoolExecutor(max_workers=3)as pool:
                    print(sc,'changed rays',dict(pool.map(one,gs)),flush=True)
            del a,d
    if len(scenes)==len(SCENES):A.save_csv(MET/'geo_rays8.csv',stats)


def main():
    if not __debug__:raise RuntimeError('run without python -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='*',choices=None)
    p.add_argument('--scene',action='append',choices=SCENES)
    p.add_argument('--summary',action='store_true',help='only rebuild CPU tables')
    p.add_argument('--no-summary',action='store_true')
    p.add_argument('--ray-check',action='store_true',help='original CPU ray control only')
    p.add_argument('--prepare-rays',action='store_true',help='CPU only, cache all available geometry ray winners')
    p.add_argument('--available',action='store_true')
    p.add_argument('--force',action='store_true')
    p.add_argument('--max-mib',type=int,default=2100)
    p.add_argument('--decode-workers',type=int,choices=(1,2,3),default=2)
    p.add_argument('--wait-seconds',type=int,default=0,help='allow the predictor to finish each missing scene')
    args=p.parse_args()
    tags=tuple(dict.fromkeys(args.tags or DEFAULT))
    scenes=tuple(dict.fromkeys(args.scene or SCENES))
    for t in tags:spec(t)
    TMP.mkdir(exist_ok=True,parents=True)
    if args.ray_check or args.prepare_rays:return ray_check(scenes,args.prepare_rays)
    todo={};waiting=[]
    if not args.summary:
        for sc in scenes:
            for t in tags:
                sig=signature(sc,t)
                if not args.force and current(sc,t,sig):continue
                if not sig and args.wait_seconds:
                    todo.setdefault(sc,{})[t]=None
                    continue
                if not sig:waiting.append((t,sc));continue
                todo.setdefault(sc,{})[t]=sig
        print('ready',sum(map(len,todo.values())),'waiting',len(waiting),flush=True)
    if todo:
        import torch
        eval6.TMP=TMP
        S=eval6._runtime()
        import observations as ob
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(args.max_mib*1024**2/total,device=0)
        with tempfile.TemporaryDirectory(dir=TMP)as work,torch.no_grad():
            fun=ob.build(Path(work))
            for sc,group in todo.items():
                for tag in list(group):
                    if group[tag]is not None:continue
                    deadline=time.monotonic()+args.wait_seconds
                    while time.monotonic()<deadline:
                        group[tag]=signature(sc,tag)
                        if group[tag]:break
                        time.sleep(1)
                    if not group[tag]:
                        del group[tag]
                        waiting.append((tag,sc))
                if not group:continue
                with tempfile.TemporaryDirectory(dir=work)as tmp:
                    scene(sc,group,fun,S,Path(tmp),args.decode_workers)
                gc.collect()
                torch.cuda.empty_cache()
                print('peak reserved MiB',round(torch.cuda.max_memory_reserved()/1024**2,1),flush=True)
    if not args.no_summary:report()
    if waiting and not args.available:raise SystemExit('Missing method, geometry or projection inputs '+str(waiting))


def read_outputs(sc,tag,audit):
    src=OUT/tag
    rows=eval6.read_csv(src/f'{sc}.csv')
    metadata=json.loads((src/f'{sc}.json').read_text())
    ref=A.reference(sc)
    records=defaultdict(dict)
    expected={(g,m)for g in matched(tag)for m in modes_for(tag)}
    unique={}
    for r in rows:
        k=A.key(r);base=ref[k]
        g,m=r['geometry'],r['mode']
        d=records[g,m]
        require((g,m)in expected and k not in d and r['method']==tag,'duplicate or unexpected geometry row')
        d[k]=r
        for f in (*eval6.KEYS,'name','size','env','source','view','gt_px'):
            require(r[f]==base[f],f'changed projection {sc}/{f}')
        if m in MODES:require(r['used_seed']==r['seed' if m=='fixed'else 'picked'],'wrong decoder seed')
        require(int(r['changed'])==int(r['picked']!=r['seed']),'wrong seed change counter')
        sel=(r['sha256'],r['n'])
        require(unique.setdefault(r['used_seed'],sel)==sel,'same seed decoded differently')
        gt,pos,fp,fn=map(int,[r['gt_px'],r['px'],r['fp'],r['fn']])
        hit=gt-fn
        require(hit==pos-fp and 0<=hit<=min(pos,gt)and float(r['iou'])==hit/(gt+fp)
                and float(r['precision'])==hit/max(1,pos)and float(r['recall'])==hit/gt,'pixel counts mismatch')
    require(set(records)==expected,'missing geometry arm')
    out={}
    for key,d in records.items():
        require(d.keys()==ref.keys(),f'{sc}/{tag}/{key}: targets differ')
        out[key]=[d[k]for k in ref]
    refsha=None
    if A.valid(HOME/'eval'/tag,sc):
        refsha=json.loads(A.receipt(HOME/'eval'/tag,sc).read_text())['query_sha256']
    feature_file=spec(tag)[2]/f'surface_{sc}.json'
    feature=json.loads(feature_file.read_text())
    require(feature['semantics']==metadata['checks']['semantics'],'feature binding changed')
    for g in matched(tag):
        [run]=eval6.read_csv(runfile(sc,g,'checks'))
        same=metadata['checks']['semantics']==run['final_feature_sha256']
        role='photometric'if g=='rgb'else ('same'if feature['width']==32 else 'teacher_pc32')
        require(same==(role=='same'),f'{sc}/{tag}/{g}: unmatched segmentation and reconstruction semantics')
        fixed=out[g,'fixed'];picked=out[g,'repick']
        require(all(a['coverage']==b['coverage'] and a['picked']==b['picked']for a,b in zip(fixed,picked)),
                'ray winner changed across decoder modes')
        srcs=[r for r in fixed if r['source']=='True']
        new=np.array([r['picked']for r in srcs],'i4')
        old=np.array([r['seed']for r in srcs],'i4')
        require(metadata['picks'][g]==sha(new)and metadata['original']==sha(old),'ray list order mismatch')
        if refsha is not None:require(refsha==[r['sha256']for r in srcs],'fixed ID set changed')
        audit.append(dict(scene=sc,method=tag,geometry=g,n=metadata['n'],queries=len(srcs),
                          projections=len(fixed),changed=int((old!=new).sum()),misses=int((new<0).sum()),
                          source_matches=len(srcs),control=metadata['control']or '',fixed_sha_checked=int(refsha is not None),
                          reconstruction_role=role,gsn_width=feature['width'],reconstruction_feature_sha256=run['final_feature_sha256'],
                          frozen_sha256=metadata['checks']['semantics'],graph_sha256=metadata['checks']['graph'],
                          original_sha256=metadata['original'],picked_sha256=metadata['picks'][g],
                          **{k+'_sha256':v for k,v in metadata['geometry'][g].items()}))
    return out


def report():
    source={}
    for sc in SCENES:source.update(A.reference(sc))
    indices=stat8.indexed(source);keys=list(source)
    summary=[];pairs=[];steps=[];audit=[];progress=[];inference=[];changes=[]
    for tag in DEFAULT:
        done=[sc for sc in SCENES if current(sc,tag,signature(sc,tag))]
        progress.append(dict(method=tag,complete=len(done),missing=' '.join(sc for sc in SCENES if sc not in done)))
        scores=defaultdict(list)
        for sc in done:
            for key,rows in read_outputs(sc,tag,audit).items():scores[key].extend(rows)
        if len(done)!=len(SCENES):continue
        arm=spec(tag)[0]
        arr={}
        for key,rows in scores.items():
            require([A.key(r)for r in rows]==list(source),f'{tag}: row order drift')
            arr[key]={k:np.array([float(r[k]or 0.)for r in rows])for k in
                      ('iou','precision','recall','coverage','n','bleed','fp','fn','changed','picked','seed','used_seed')}
        # Compare the actual seed changes, retaining every evaluation view.
        # A seed can switch even for a near-identical coverage or shape score.
        contrasts=[('geometry','rgb',arm)]
        if arm.endswith('_refine'):
            middle=matched(tag)[1]
            contrasts.extend([('input','rgb',middle),('projection',middle,arm)])
        for test,lhs,rhs in contrasts:
            for i,(r0,r1) in enumerate(zip(scores[lhs,'repick'],scores[rhs,'repick'])):
                if r0['picked']==r1['picked']:continue
                keys0=(*eval6.KEYS,'view','source','name','size')
                d0=float(scores[rhs,'fixed'][i]['iou'])-float(scores[lhs,'fixed'][i]['iou'])
                d1=float(r1['iou'])-float(r0['iou'])
                changes.append(dict(method=tag,test=test,reference=lhs,geometry=rhs,
                              center=int(i in indices['all']),**{k:r0[k]for k in keys0},
                              seed0=r0['picked'],seed1=r1['picked'],count0=r0['n'],count1=r1['n'],
                              fp0=r0['fp'],fp1=r1['fp'],fn0=r0['fn'],fn1=r1['fn'],
                              iou0=r0['iou'],iou1=r1['iou'],fixed_delta=d0,repick_delta=d1,
                              differential_repick=d1-d0))
        for group,ix in indices.items():
            queries={}
            for i in ix:queries.setdefault(keys[i][:-1],i)
            probes=list(queries.values())
            compact={}
            for (g,m),x in arr.items():
                pick=x['picked'if m=='fixed'else 'used_seed'][probes]
                r=dict(method=tag,geometry=g,mode=m,group=group,n=len(ix),
                       **{k:x[k][ix].mean()for k in ('iou','precision','recall','coverage')},
                       fp=int(x['fp'][ix].sum()),fn=int(x['fn'][ix].sum()),
                       bleed=int(x['bleed'][ix].sum())if group.startswith('scan')else '',
                       mean_points=x['n'][ix].mean(),queries=len(probes),changed=int((pick!=x['seed'][probes]).sum()),
                       misses=int((pick<0).sum()))
                r['repick_effect']=(x['iou'][ix]-arr[g,'fixed']['iou'][ix]).mean()
                summary.append(r)
                compact[g,m]=r
            for m in modes_for(tag):
                lhs=compact['rgb',m];rhs=compact[arm,m]
                left=arr['rgb',m];right=arr[arm,m]
                pick_field='picked'if m=='fixed'else 'used_seed'
                delta=right['iou'][ix]-left['iou'][ix]
                labels=dict(method=tag,group=group,mode=m,geometry=arm)
                pairs.append(dict(**labels,n=len(ix),rgb_iou=lhs['iou'],teacher_iou=rhs['iou'],
                                  delta=delta.mean(),**stat8.paired_directions(delta),queries=len(probes),
                                  seed_disagreements=int((right[pick_field][probes]!=left[pick_field][probes]).sum()),
                                  delta_precision=rhs['precision']-lhs['precision'],delta_recall=rhs['recall']-lhs['recall'],
                                  delta_coverage=rhs['coverage']-lhs['coverage'],extra_fp=rhs['fp']-lhs['fp'],
                                  extra_fn=rhs['fn']-lhs['fn'],extra_bleed=rhs['bleed']-lhs['bleed']if lhs['bleed']!=''else '',
                                  differential_repick=rhs['repick_effect']-lhs['repick_effect']))
                if group in stat8.PROBES:
                    _,inf=stat8.clustered(delta,ix,keys,labels)
                    if inf:inference.append(inf)
                if arm.endswith('_refine'):
                    middle=compact[matched(tag)[1],m]
                    steps.append(dict(**labels,n=len(ix),rgb=lhs['iou'],input=middle['iou'],refine=rhs['iou'],
                                      input_minus_rgb=middle['iou']-lhs['iou'],
                                      refine_minus_input=rhs['iou']-middle['iou'],refine_minus_rgb=delta.mean()))
    # Telescope the end-to-end gap through the common RGB geometry. This is a
    # path-dependent accounting identity, not an assumption of additivity.
    decomposition=[]
    table={(r['method'],r['geometry'],r['mode'],r['group']):r['iou']for r in summary}
    for r in steps:
        tag=r['method'];t,_,s=tag.partition('_')
        mode=r['mode'];g=r['group']
        ref=t+('_native'if s.endswith('_native')else '_split')
        if (ref,t,mode,g)not in table:continue
        a,b=table[ref,t,mode,g],table[ref,'rgb',mode,g]
        c,d,e=r['rgb'],r['input'],r['refine']
        error=(e-a)-((b-a)+(c-b)+(d-c)+(e-d))
        require(abs(error)<1.e-12,'end-to-end decomposition mismatch')
        decomposition.append(dict(method=tag,reference=ref,mode=mode,group=g,n=r['n'],
                                  raw=a,raw_on_rgb=b,refine_on_rgb=c,refine_on_input=d,refine=e,
                                  delta_system=e-a,raw_to_rgb=b-a,decoder_on_rgb=c-b,input_geometry=d-c,
                                  gradient_projection=e-d,net_geometry=(b-a)+(e-c),closure_error=error))
    for name,rows in [('summary',summary),('pairs',pairs),('steps',steps),('audit',audit),('inference',inference),
                      ('decomp',decomposition),('changes',changes),
                      ('progress',progress)]:
        dst=MET/f'geo_{name}8.csv'
        if rows:A.save_csv(dst,rows)
        elif dst.exists():dst.unlink()
    print('geometry method, mode, RGB, corresponding teacher, delta (pp), different ray picks / 43')
    for r in pairs:
        if r['group']=='all':
            print(r['method'],r['mode'],*[f"{r[f]*100:.3f}" for f in ('rgb_iou','teacher_iou','delta')],r['seed_disagreements'])
    print('complete',sum(r['complete']==len(SCENES)for r in progress),'of',len(progress),'methods')


if __name__=='__main__':main()
