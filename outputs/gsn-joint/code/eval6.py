"""Causal, frozen-geometry projection on the V5 relief camera rays.

From outputs/gsn-joint use source ../gsn-online/code/env5.sh, then
  "$py" code/eval6.py verify all
  "$py" code/eval6.py score SCENE PREDICTIONS.npz [--out DIR]

For method M, M__ids is concatenated 3-D integer IDs, M__offsets has
len(tasks(scene))+1 entries, starting at 0 and ending at len(M__ids).
Columns match the V5 per-scene projection CSV. The decoder never receives
polygons. Reuse each prediction across all scored viewpoints.
"""
from pathlib import Path
import argparse, csv, hashlib, io, json, os, re, sys, tempfile, zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'eval'
TMP=Path('/dev/shm/gsn6/eval')
BASE=ROOT.parent/'gsn-online'
SCENES=('horse','garden','room','scan97','truck','lounge','bonsai','scan24')
KEYS=('scene','direction','idx','click','src','x','y','seed')
COUNTS=('idx','click','src','x','y','seed')

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def tasks(scene):
    """Return only public prompt fields. Never pass reference IDs to the decoder."""
    if scene not in SCENES: raise ValueError('unknown scene')
    return [{k:int(r[k]) if k in COUNTS else r[k] for k in KEYS}
            for r in read_csv(BASE/'metrics/archive_replay_relief.csv') if r['scene']==scene]

def unpack_predictions(file,n):
    with np.load(file,allow_pickle=False) as z:
        methods=[k[:-5] for k in z.files if k.endswith('__ids')]
        if not methods or len(z.files)!=len(set(methods))*2: raise ValueError('need one __ids and __offsets per method')
        out={}
        for method in methods:
            ids=z[method+'__ids'];offsets=z[method+'__offsets']
            if ids.ndim!=1 or ids.dtype.kind not in 'iu': raise ValueError('flat integer IDs required')
            if (offsets.shape!=(n+1,) or offsets.dtype.kind not in 'iu' or offsets[0]!=0 or
                    offsets[-1]!=len(ids) or np.any(offsets[1:]<offsets[:-1])):
                raise ValueError('invalid offsets')
            out[method]=[ids[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
    return out

def checked_predictions(pred,queries,n):
    if not pred:raise ValueError('no methods')
    out={}
    for m,sets in pred.items():
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',m) or m in ('gt','negative','file','allow_pickle'):
            raise ValueError('invalid method name')
        if len(sets)!=len(queries):raise ValueError(f'{m}: wrong number of predictions')
        out[m]=[]
        for q,ids in zip(queries,sets):
            ids=np.asarray(ids)
            if ids.ndim!=1 or (len(ids) and (ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=n
                or len(np.unique(ids))!=len(ids) or q['seed']<0)):
                raise ValueError(f'{m}: malformed, duplicate or out-of-range IDs for {q}')
            out[m].append(np.ascontiguousarray(ids,dtype=np.int32))
    return out

def _runtime():
    TMP.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('GSN5_TMP',str(TMP))
    src=ROOT.parents[1]/'work'/'interactive'/'corrected'
    if str(src) not in sys.path:sys.path[:0]=[str(src),str(src/'libs')]
    import torch,score_rbf as S
    torch.set_num_threads(1)
    if not torch.cuda.is_initialized():S.setup_device()
    return S

def _prepare(sc,folder,queries):
    from archive5 import rebuild
    meta=json.loads((BASE/f'models/graph_relief_{sc}.json').read_text())
    with zipfile.ZipFile(BASE/f'checkpoints/relief/{sc}.zip') as z:
        checks=json.loads(z.read('sha256.json'))
        def read(name):
            raw=z.read(name)
            assert hashlib.sha256(raw).hexdigest()==checks[name]
            return raw
        step=json.loads(read('training.json'))['checkpoints'][0]
        prefix=f'samples/{step}/'
        cfg=json.loads(read(prefix+'config.json'))
        assert Path(cfg['project']).resolve()==ROOT.parents[1]/'work/interactive/corrected'
        for src in set(q['src'] for q in queries):
            with np.load(io.BytesIO(read(prefix+f'obs/pick{src}.npz')))as data:
                rays=data['ids']
                for q in queries:
                    if q['src']==src:assert int(rays[q['y'],q['x']])==q['seed']
        raw=rebuild(z)
        assert hashlib.sha256(raw).hexdigest()==meta['model_sha256']
        ply=folder/'verified.ply';ply.write_bytes(raw)
        cfg['model']=str(ply)
        (folder/'config.json').write_text(json.dumps(cfg))
        return meta

def score_scene(scene,predictions,arm='relief',out=DEST,verify=False):
    if arm!='relief':raise ValueError('V6 benchmark requires the exactly matched relief geometry')
    queries=tasks(scene)
    S=_runtime()
    import torch
    from eval_extended import all_masks
    from perf5 import save
    out=Path(out);(out/'masks').mkdir(parents=True,exist_ok=True)
    old=read_csv(BASE/f'metrics/relief5_{scene}.csv')
    oldmap={(r['direction'],int(r['idx']),int(r['click']),int(r['view'])):r for r in old}
    assert len(old)==len(oldmap)
    with tempfile.TemporaryDirectory(dir=TMP,prefix=scene+'-') as td,torch.no_grad():
        folder=Path(td)
        meta=_prepare(scene,folder,queries)
        sets=checked_predictions(predictions,queries,meta['n'])
        renderer=S.Renderer(folder)
        import non_diff_mechanism
        assert str(S.RUN/'corrected') in non_diff_mechanism._C.__file__
        assert len(renderer.rgb)==meta['n']
        assert hashlib.sha256(renderer.m._semantic.cpu().numpy().tobytes()).hexdigest()==meta['feature_sha256']
        labels=list(S.ground_truth(S.RUN/'scenes'/scene,renderer))
        rows=[];nviews=0
        for i,q in enumerate(queries):
            selections={m:(group[i],) for m,group in sets.items()}
            hashes={m:S.fnv(ids[0]) for m,ids in selections.items()}
            name,size,env,views=labels[q['idx']]
            center=(q['direction']=='A' and q['click']==0)
            for v,(gt,neg) in views.items():
                A,pix=all_masks(renderer,v,selections)
                key=(q['direction'],q['idx'],q['click'],v)
                ref=oldmap[key]
                coverage=float((A[gt]>=.5).mean())
                assert coverage==float(ref['coverage'])
                masks={'gt':gt}
                if neg is not None:masks['negative']=neg
                for m,(ids,) in selections.items():
                    raw=pix[m]
                    if not np.isfinite(raw).all():raise ValueError('invalid splat')
                    pred=raw>=.5
                    row=dict(q,arm=arm,name=name,size=size,env=env,view=v,source=v==q['src'],
                            method=m,n=len(ids),hash=hashes[m],**S.score(pred,gt),
                            norm_iou=S.score((A>.05)&(raw>=.5*A),gt)['iou'],
                            coverage=coverage,gt_px=int(gt.sum()),bleed=int((pred&neg).sum()) if neg is not None else '')
                    compare=(*KEYS,'name','size','env','view','source','gt_px','coverage')
                    if verify:compare=tuple(k for k in ref if k not in ('arm','method'))
                    for k in compare:
                        assert str(row[k])==ref[k],(scene,key,m,k,row[k],ref[k])
                    rows.append(row)
                    if center:masks[m]=pred
                if center:
                    f=f"{scene}_{q['idx']}_{v}.npz"
                    if verify:
                        with np.load(BASE/'evidence/shared_masks/relief'/f)as orig:
                            assert np.array_equal(masks['reference'],orig['shared'])
                    dest=out/'masks'/f
                    with dest.with_suffix('.part').open('wb')as fp:np.savez_compressed(fp,**masks)
                    dest.with_suffix('.part').replace(dest)
                    nviews+=1
        assert len(rows)==len(old)*len(sets)
        save(out/f'{scene}.csv',rows)
    print('verified' if verify else 'scored',scene,len(queries),'clicks',len(old),'projections',nviews,'centers',len(sets),'methods',flush=True)
    return rows

def reference(scene):
    from click5 import create,run
    q=tasks(scene)
    ids=run(create(scene,4,'shared',arm='relief'),[r['seed'] for r in q])
    ref=[r for r in read_csv(BASE/'metrics/archive_replay_relief.csv')if r['scene']==scene]
    assert len(ids)==len(ref)
    for x,r in zip(ids,ref):assert hashlib.sha256(x.tobytes()).hexdigest()==r['sha256']
    return ids

def main():
    import gc
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','score'])
    parser.add_argument('scene',choices=['all',*SCENES])
    parser.add_argument('path',type=Path,nargs='?')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    os.environ['GSN5_TMP']=str(TMP)
    TMP.mkdir(parents=True,exist_ok=True)
    verify=args.action=='verify'
    if verify and args.path:parser.error('verify re-runs V5 without input predictions')
    if not verify and not args.path:parser.error('score needs an NPZ file or directory')
    dest=args.out or (DEST/'verify' if verify else DEST)
    n=0
    for sc in (SCENES if args.scene=='all' else [args.scene]):
        if verify:
            pred={'reference':reference(sc)}
        else:
            f=args.path/f'{sc}.npz' if args.path.is_dir() else args.path
            pred=unpack_predictions(f,len(tasks(sc)))
        n+=len(score_scene(sc,pred,out=dest,verify=verify))//len(pred)
        gc.collect()
    if args.scene=='all':
        assert sum(len(tasks(sc))for sc in SCENES)==402 and n==761
        assert len(list((dest/'masks').glob('*.npz')))==113
        print('OK 402 prompts, 761 projections and 113 center masks',flush=True)
if __name__=='__main__':main()
