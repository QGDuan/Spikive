"""Frozen V33 protocol. Retrospective comparison, no fitting or network calls."""
from pathlib import Path
import sys, os, hashlib, csv, gc, json, time, argparse
from collections import defaultdict
import numpy as np
J=Path(__file__).resolve().parent
M=Path(os.environ['M']); T=J.parents[1]/'spikive-v33'
ROOTS={'main':T/'judge','confirm':T/'judge/confirm','clock':T/'timejudge'}
OLD={'main':T/'predictions','confirm':T/'confirm','clock':T/'clock/blind'}
TOTALS={'main':(260,446),'confirm':(116,190),'clock':(89,145)}
if not __debug__: raise RuntimeError('Assertions required')
# Historical imports use read-only relative paths. Output is confined to this branch.
os.chdir(T/'judge')
sys.path.insert(0,str(T/'judge'))
from judge33a import optical,projection,measure,sha,read,rows,hd,torch,score,alias,C
os.chdir(J)
torch.cuda.set_per_process_memory_fraction(1900*2**20/torch.cuda.get_device_properties(0).total_memory)
def write_json(f,obj):
    f.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write_csv(f,r):
    with f.open('w',encoding='utf-8-sig')as o:
        w=csv.DictWriter(o,fieldnames=r[0].keys());w.writeheader();w.writerows(r)
def verify_metadata():
    replay=read(ROOTS['main']/'replay.json')
    assert hd(score.__file__)==replay['projection'] and hd(ROOTS['main']/'optics.py')==replay['optics']
    batch=defaultdict(lambda:defaultdict(list))
    images={}; seeds={}; links={}; hist={}; tests={}; evidence={}
    for b,d in ROOTS.items():
        receipts=read(d/'receipt.json')['checksums']
        for f,orig in receipts.items():assert hd(d/f)==orig,(d,f)
        evidence[b]=hd(d/'receipt.json')
        lk=read(d/'reference_lock.json')
        assert lk['enrollment']==hd(d/'lock.json')
        assert hd(d/'cameras.json')==hd(T/'judge/cameras.json')
        for f,h in lk['files'].items():assert hd(d/f)==h
        for key in ('weights','predictor'):assert tests.setdefault(key,lk[key])==lk[key]
        for k in ('seeds','new-seeds'):seeds[b,k]=read(d/f'{k}.json')
        assert len(seeds[b,'new-seeds'])==28
        for im in rows(d/'images.csv'):
            s=im['scene'];v=int(im['view']);c=C[s,v]
            assert not c['trained'] and c['sha256']==im['image_sha']==hd(c['source'])
            assert hd(d/f'references/{s}_{v}.npz')==im['pack']
            images[b,s,v]=im
        for row in rows(d/'references.csv'):
            s=row['scene'];v=int(row['view']); i=int(row['i'])
            batch[s][v].append((b,row))
            assert int(row['seed'])==seeds[b,'seeds'][s][i]
            assert int(row['k'])==int(np.argmax([float(row[f'quality_{k}'])for k in range(3)]))
        for row in rows(d/'views.csv'):
            if row['arm'] not in ('V33','V33S','W14','V33Middle','V33Part','V33Whole'):continue
            code=b,row['scene'],int(row['i']),int(row['view']),row['arm']
            assert code not in hist
            hist[code]=row
        ns,nt=TOTALS[b]
        assert lk['points']==ns and lk['prompts']==ns+nt and lk['images']==sum(t[0]==b for t in images)
    for r in rows(T/'supplement/replay.csv'):
        links['main',r['scene'],int(r['i'])]=r['chosen']
    assert len(links)==260
    evidence.update(renderer=hd(score.__file__),optics=replay['optics'],**tests)
    return seeds,batch,images,hist,links,evidence
def matched(rep,m):
    for f in ('member','visible','mask','ref','ply_sha','name','size'):
        assert m[f]==rep[f],(m['scene'],m['arm'],m['i'],m['view'],f,m[f],rep[f])
    for f in ('tp','fp','fn','used_seed','pred_hit','selected','uncovered','area','hit','source'):
        assert int(rep[f])==int(m[f]),(rep,m)
    for f in ('iou','precision','recall','coverage'):assert abs(float(rep[f])-m[f])<1e-12
@torch.inference_mode()
def run(tag,source):
    st=time.perf_counter()
    rebuild=tag=='baseline'
    if rebuild: source=J/'frozen'
    assert tag in ('baseline','trial')
    dest=J/tag
    assert not (dest/'receipt.json').exists()
    dest.mkdir(exist_ok=True)
    cache=M/tag;cache.mkdir(exist_ok=True)
    seeds,batch,images,hist,links,proof=verify_metadata()
    arms=None;inputs={}
    for b in ROOTS:
        for s in sorted(batch):
            f=source/b/f'{s}.npz'
            inputs[str(f)]=hd(f)
            with np.load(f,allow_pickle=False) as z:
                if arms is None:arms=sorted(z.files)
                assert len(arms)>0 and sorted(z.files)==arms,(f,z.files,arms)
    if rebuild:assert arms==['V0.0']
    else:assert arms==['Direct','Init','V0.1','V0.1-M']
    for b in ROOTS:assert seeds[b,'seeds']==read(J/'seeds'/f'{b}.json')
    proof['inputs']=inputs
    proof['arms']=arms
    proof['program']=hd(__file__)
    write_json(dest/'inputs.json',proof)
    tensor_cache={}; combined=[]
    n_calls=0
    for s in sorted(batch):
        disk={}
        for b in ROOTS:
            with np.load(source/b/f'{s}.npz',allow_pickle=False) as z:pred={a:z[a]for a in arms}
            for arm,ar in pred.items():tensor_cache[b,arm]=ar
        for phase in ['legacy']:
            model,cols,ply_sha=optical(s,phase); n=len(cols)
            chosen={}; masks={}; rows_scene=[]
            for (b,arm),ar in tensor_cache.items():
                ids=seeds[b,'seeds'][s]
                assert ar.shape==(len(ids),(n+7)//8) and ar.dtype==np.uint8,(b,arm,s,ar.dtype,ar.shape,n)
                u=np.unpackbits(ar,axis=1)
                assert not u[:,n:].any()
                for i,k in enumerate(ids):
                    assert 0<=k<n and u[i,k],(b,s,i,k,arm)
                    chosen[b,i,arm]=(sha(ar[i]),int(u[i].sum()),k)
                    masks[b,i,arm]=ar[i]
                del u
            for v,records in batch[s].items():
                todo=records
                if not todo: continue
                c=C[s,v]; w,h=c['size']
                orders={(b,int(z['i']),a):masks[b,int(z['i']),a] for b,z in todo for a in arms if (b,int(z['i']),a) in masks}
                if not orders:continue
                out=projection(model,cols,c,orders);n_calls+=1
                cov=out.pop('coverage');vis=sha(cov);disk[vis]=cov
                for b in sorted({g for g,z in todo}):
                    labeled=[z for g,z in todo if b==g]
                    assert len(labeled)==int(images[b,s,v]['clicks'])
                    with np.load(ROOTS[b]/f'references/{s}_{v}.npz',allow_pickle=False)as ref:
                        for z in labeled:
                            i,x,y,k=[int(z[key])for key in ('i','x','y','k')]
                            target=ref[f'{x}_{y}'][k]
                            assert z['ref']==sha(target)
                            for a in arms:
                                key=b,i,a
                                if key not in chosen:continue
                                pred=out[key];sig=sha(pred);disk[sig]=pred
                                stats=measure(pred,target,cov,w*h)
                                assert stats['tp']+stats['fn']==int(z['area'])
                                m,sz,seed=chosen[key]
                                point=dict(batch=b,arm=a,**z,physical=alias(s),optics=phase,ply_sha=ply_sha,used_seed=seed,
                                           n=n,selected=sz,member=m,mask=sig,visible=vis,
                                           pred_hit=int(np.unpackbits(pred,count=w*h)[y*w+x]),**stats)
                                if rebuild and b=='main':matched(hist[b,s,i,v,'W14'],point)
                                assert int(z['seed'])==seed
                                rows_scene.append(point)
            del model,cols
            gc.collect();torch.cuda.empty_cache()
            combined.extend(rows_scene)
        tensor_cache.clear()
        np.savez_compressed(cache/f'{s}.npz',**disk)
        print(s,len(combined),'peak MiB',round(torch.cuda.max_memory_reserved()/2**20),'seconds',round(time.perf_counter()-st,2),flush=True)
    for f,hx in inputs.items():assert hd(f)==hx,f
    for b,(ns,nt) in TOTALS.items():
        for a in arms:
            r=[i for i in combined if i['batch']==b and i['arm']==a]
            assert len(r)==ns+nt and sum(int(z['source'])for z in r)==ns
    write_csv(dest/'views.csv',combined)
    assert torch.cuda.max_memory_reserved()/2**20 < 2048
    write_json(dest/'receipt.json',dict(tag=tag,program=hd(__file__),inputs=hd(dest/'inputs.json'),views=hd(dest/'views.csv'),
          count=len(combined),camera_batches=n_calls,arms=arms,cache={f.name:hd(f) for f in sorted(cache.glob('*.npz'))},
          MiB=torch.cuda.max_memory_reserved()/2**20,seconds=time.perf_counter()-st))
    print('PASS',tag,len(combined),n_calls,round(time.perf_counter()-st,3),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--source',type=Path,default=J.parent/'predictions')
    args=parser.parse_args()
    assert args.tag.isidentifier()
    run(args.tag,args.source.resolve())

