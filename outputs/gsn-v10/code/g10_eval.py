"""Reproject ordered IDs under the matching archive geometry. Read GT after decoding.
Uses CUDA 2DGS alpha compositing, tri-channel label packing. Center masks packed as bits.
"""
from g10 import *
import stat8,geo_eval8 as g,audit8 as audit
from collections import defaultdict
from itertools import groupby
import gzip
def read_ids(sc,t,tag):
    with np.load(ROOT/f'ids/{sc}_{t}_{tag}.npz')as z:
        ids=z['ids'];ix=z['offsets']
        return [ids[i:j]for i,j in zip(ix,ix[1:])],{k:z[k]for k in z.files if k not in ('ids','offsets')}
def bundle(sc,t,tags,qs,src,n):
    seeds=get_seeds(sc,t,src)
    Q=[dict(q,seed=int(s))for q,s in zip(qs,seeds)]
    out={};times={}
    for tag in tags:
        seq,timing=read_ids(sc,t,tag[1:] if src=='proxy' else tag)
        assert np.array_equal(seeds,timing['seeds'])
        out[tag]=seq;times[tag]=timing
    return ev.checked_predictions(out,Q,n),times
def project(R,labels,qs,pred,checks):
    jobs=defaultdict(dict);lookup={};centers={};out={};masks={};coverage={}
    for i,q in enumerate(qs):
        idx=q['idx']
        for v,(gt,neg)in labels[idx][-1].items():
            if (idx,v)not in masks:
                masks[idx,v]=(torch.as_tensor(gt,device='cuda'),None if neg is None else torch.as_tensor(neg,device='cuda'),int(gt.sum()))
            for tag,ids in pred.items():
                hits=ids[i];h=sha(hits)
                jobs[v].setdefault((idx,h),hits)
                lookup[tag,i,v]=idx,h,v
                if q['direction']=='A' and q['click']==0:centers[idx,h,v]=None
    for v,items in jobs.items():
        queue=list(items.items());packets=[];metrics=[]
        for pos in range(0,len(queue),3):
            pack=queue[pos:pos+3];R.rgb.zero_()
            for c,(_,ids)in enumerate(pack):
                R.rgb[torch.as_tensor(ids,dtype=torch.long,device='cuda'),c]=1.
            frame=R.render(R.camera(v),R.m,R.pipe,R.bg,override_color=R.rgb)
            alpha=frame['rend_alpha'][0]
            if pos==0:assert sha(alpha.cpu().numpy())==checks[v],v
            ok=torch.isfinite(alpha).all()
            for c,((idx,h),_)in enumerate(pack):
                gt,neg,actual=masks[idx,v]
                raw=frame['render'][c]
                pixels=raw>=.5
                hit=(pixels & gt).sum()
                false=(pixels&neg).sum()if neg is not None else hit.new_zeros(())
                if (idx,v)not in coverage:coverage[idx,v]=((alpha>=.5) & gt).sum()
                packets.append((idx,h,actual,neg is not None))
                if (idx,h,v)in centers:centers[idx,h,v]=np.packbits(pixels.cpu().numpy())
                metrics.append(torch.stack([hit,pixels.sum(),false,coverage[idx,v],ok&torch.isfinite(raw).all()]))
            del frame
        stats=torch.stack(metrics).cpu().numpy()
        for (idx,h,actual,dtu),(hit,count,bleed,cov,ok)in zip(packets,stats):
            assert ok and actual>0
            hit,count,bleed,cov=map(int,(hit,count,bleed,cov))
            out[idx,h,v]=dict(iou=hit/(count+actual-hit),precision=hit/max(1,count),recall=hit/actual,
                              px=count,gt_px=actual,fp=count-hit,fn=actual-hit,
                              coverage=cov/actual,bleed=bleed if dtu else '')
        R.cam.clear()
    return {k:out[v]for k,v in lookup.items()},{k:centers[v]for k,v in lookup.items()if v in centers}
if os.getenv('GSN10_LINEAR','1')=='1':
    from g10_linear import project
def evaluate(sc,tags,S,td,source):
    qs=ev.tasks(sc)
    meta=ev._prepare(sc,td,qs)
    R=S.Renderer(td)
    import non_diff_mechanism
    assert str(S.RUN/'corrected')in non_diff_mechanism._C.__file__
    n=len(R.rgb)
    assert n==meta['n']
    cases={t:bundle(sc,t,tags,qs,source,n)for t in T}
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
    ref=audit.reference(sc)
    records=ev.read_csv(b.MET/'delivery8_views.csv')
    rows=[];last=None
    for t,(pred,tim)in cases.items():
        method='safe_'+t if source=='safe' else 'rgb10' if source=='rgb10' else 'rgb' if source in ('local','proxy')else t
        if method!=last:
            if source in ('rgb10','safe'):
                from r10_pack import restore
                target='safe_rgb' if source=='rgb10' else method
                if source=='safe':
                    from g10_geometry import geometry
                    a,verification=geometry(sc,t)
                    geom_sha=verification['geometry']
                else:
                    _,a=restore(sc,target)
                    geom_sha=sha(a[:,:61])
                R.m._opacity.copy_(torch.from_numpy(a[:,54:55].copy()))
            else:
                from g10_geometry import legacy
                a=legacy(sc,method)
            g.install(R.m,dict(xyz=a[:,:3].copy(),scale=a[:,55:57].copy(),quat=a[:,57:61].copy(),dc=a[:,6:9].copy().reshape(-1,1,3)))
            if source in ('rgb10','safe'):
                # Verify the unquantized RGB rendering's alpha, independently of the selected labels.
                path=H/f'render/{sc}/{target}_views.csv'
                published={int(row['view']):row['alpha_sha'] for row in ev.read_csv(path)} if path.exists()else {}
                reference_alpha={}
                R.rgb.zero_()
                for view in sorted(set(v for q in qs for v in labels[q['idx']][-1])):
                    direct=R.render(R.camera(view),R.m,R.pipe,R.bg,override_color=R.rgb)
                    reference_alpha[view]=sha(direct['rend_alpha'][0].cpu().numpy())
                    if view in published:assert reference_alpha[view]==published[view]
                    del direct
                    R.cam.clear()
                proof(sc,target+'_alpha',dict(scene=sc,geometry=geom_sha,views=reference_alpha))
            del a;last=method
        checks={int(r['view']):r['alpha']for r in records if r['scene']==sc and r['geometry']==method and int(r['click'])}
        if source in ('rgb10','safe'):checks=reference_alpha
        result,masks=project(R,labels,qs,pred,checks)
        buffers={tag:{}for tag in tags}
        for (tag,i,v),x in result.items():
            q=qs[i];k=audit.key(dict(q,view=v))
            ids=pred[tag][i];n=len(ids)
            row=dict(teacher=t,method=tag,geometry=method,environment=ENV[sc],**q,view=v,name=ref[k]['name'],size=ref[k]['size'],
                     source=v==q['src'],n=n,sha256=sha(ids),**{('picked'if key=='seeds'else key):a[i]for key,a in tim[tag].items()},**x)
            if q['direction']=='A'and q['click']==0:
                buffers[tag][f"i{q['idx']}_v{v}"]=masks[tag,i,v]
            rows.append(row)
        for tag,arr in buffers.items():
            np.savez_compressed(ROOT/f'masks/{sc}_{t}_{tag}.npz',**arr)
    assert len(rows)==len(ref)*len(T)*len(tags)
    print('scored',sc,len(rows),tags,flush=True)
    return rows

def run(tags,source):
    S=ev._runtime()
    torch.cuda.set_per_process_memory_fraction(1900*2**20/torch.cuda.get_device_properties(0).total_memory)
    rows=[]
    with torch.no_grad():
        for sc in SC:
            with tempfile.TemporaryDirectory()as d:r=evaluate(sc,tags,S,Path(d),source)
            rows.extend(r)
            gc.collect();torch.cuda.empty_cache()
    for tag in tags:
        selected=[r for r in rows if r['method']==tag]
        assert len(selected)==3044 and sum(r['source']for r in selected)==1608
        audit.save_csv(MET/f'g10_{tag}_views.csv',selected)
    print('reserved MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
    report(tags)

def report(tags):
    ref={}
    for sc in SC:ref.update(audit.reference(sc))
    groups=stat8.indexed(ref)
    for tag in tags:
        raw=ev.read_csv(MET/f'g10_{tag}_views.csv')
        stats=[]
        for t in (*T,'mean'):
            rows={(r['teacher'],audit.key(r)):r for r in raw}
            assert len(rows)==len(ref)*len(T)
            tt=[t]if t!='mean'else T
            x={k:np.asarray([[float(rows[m,i][k]or 0)for i in ref]for m in tt])for k in ('iou','recall','precision','fp','fn','bleed','px','gt_px','coverage','n','ms','cpu_ms','layers','blocked')}
            for grp,ix in groups.items():
                def mean(k):return float(np.mean(x[k][:,ix]))
                def count(k):return int(np.sum(x[k][:,ix]))
                stats.append(dict(teacher=t,method=tag,group=grp,n=len(ix),iou=mean('iou'),precision=mean('precision'),
                                  recall=mean('recall'),fp=count('fp'),fn=count('fn'),bleed=count('bleed') if grp.startswith('scan') else '',
                                  px=count('px'),gt_px=count('gt_px'),coverage=mean('coverage'),points=mean('n'),layers=mean('layers'),blocked=mean('blocked'),
                                  ms=mean('ms'),cpu_ms=mean('cpu_ms'),p50=float(np.median(x['ms'][:,ix])),p95=float(np.percentile(x['ms'][:,ix],95))))
        audit.save_csv(MET/f'g10_{tag}.csv',stats)
        for grp in ['all','small','large','garden','garden_large','horse','horse_large','B','five','reverse','scan24','scan97']:
            print(tag,grp,*[f"{r['iou']*100:.2f}"for r in stats if r['group']==grp],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='report':report(sys.argv[2:])
    else:run(sys.argv[2:],sys.argv[1])
