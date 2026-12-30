"""Masks enter only after immutable predictions, for validating the projected IoU.
Read the original 2DGS alpha/SHA and run the identical RGB-vs-channel check.
"""
from pathlib import Path
import sys,json,os,hashlib,csv,tempfile,gc
import numpy as np
import g10_eval as v
from g10_eval import ev, stat8, audit,sha, g, torch
p=Path(__file__).resolve().parents[1]
tmp=Path(os.environ['P11_TMP'])
met=p/'metrics'
keys=json.loads((tmp/'keys.json').read_text())
T=('sam1','sam2','dinov3','radio')
def gather(sc,t,tags):
    key=f'{sc}_{t}'
    k=keys[key]
    n=k['n'];seeds=np.array(k['seeds'],'i4')
    qs=ev.tasks(sc)
    assert len(qs)==len(seeds)
    Q=[dict(q,seed=int(s))for q,s in zip(qs,seeds)]
    pred={};tim={};proofs=[]
    for tag in tags:
        if tag.startswith(('F5','F8')) and t!='sam1':continue
        if tag in ('Z','WZ'):
            pred[tag],tim[tag]=v.read_ids(sc,t,tag)
            assert np.array_equal(tim[tag]['seeds'],seeds)
            continue
        dest=tmp/f'raw/{key}_{tag}'
        h=json.loads(dest.with_suffix('.json').read_text());proof=h['proof']
        data=np.fromfile(dest.with_suffix('.bin'),'<i4')
        assert sha(data)==proof['result'] and proof['adjSha']==k['adj'] and proof['ply_sha']==k['ply_sha']
        mat=np.array(h['rows'])
        assert mat.shape==(len(seeds),6) and np.array_equal(seeds,mat[:,0])
        ptr=np.r_[0,np.cumsum(mat[:,1].astype('i8'))]
        assert ptr[-1]==len(data)
        pred[tag]=[data[i:j]for i,j in zip(ptr,ptr[1:])]
        assert all((len(a)==0 and s<0)or(a[0]==s and len(a)==w[-1] and np.all(np.diff(w)>0))for a,w,s in zip(pred[tag],h['waves'],seeds))
        tim[tag]=dict(seeds=seeds,ms=mat[:,2],cpu_ms=mat[:,3],layers=mat[:,4].astype('i4'),blocked=mat[:,5].astype('i4'))
        np.savez_compressed(tmp/f'ids/{key}_{tag}.npz',ids=data,offsets=ptr,**tim[tag])
        proofs.append(proof)
    return ev.checked_predictions(pred,Q,n),tim,proofs

def score(sc,S,tags,folder):
    qs=ev.tasks(sc)
    meta=ev._prepare(sc,folder,qs)
    R=S.Renderer(folder)
    import non_diff_mechanism
    assert str(S.RUN/'corrected') in non_diff_mechanism._C.__file__
    n=len(R.rgb)
    assert n==meta['n']
    cases={t:gather(sc,t,tags)for t in T}
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
    ref=audit.reference(sc)
    rows=[];proof=[]
    for t,(pred,tim,traces) in cases.items():
        if not pred:continue
        key=f'{sc}_{t}';k=keys[key];assert k['n']==n
        a=np.memmap(v.H/'ply'/k['path'],dtype='<f4',mode='r',offset=k['header'],shape=(n,110))
        assert sha(a[:,:61])==k['geometry_sha']
        R.m._opacity.copy_(torch.from_numpy(a[:,54:55].copy()))
        g.install(R.m,dict(xyz=a[:,:3].copy(),scale=a[:,55:57].copy(),quat=a[:,57:61].copy(),dc=a[:,6:9].copy().reshape(-1,1,3)))
        target='safe_'+t
        alpha=json.loads((v.H/f'models/general10/proof/{sc}_{target}_alpha.json').read_text())
        assert alpha['geometry']==k['geometry_sha']
        checks={int(i):h for i,h in alpha['views'].items()}
        results,masks=v.project(R,labels,qs,pred,checks)
        for (tag,i,view),r in results.items():
            query=qs[i];refid=audit.key(dict(query,view=view));ids=pred[tag][i]
            row=dict(teacher=t,method=tag,geometry=target,environment=v.ENV[sc],**query,view=view,name=ref[refid]['name'],size=ref[refid]['size'],source=view==query['src'],n=len(ids),sha256=sha(ids),**{('picked'if key=='seeds'else key):a[i]for key,a in tim[tag].items()},**r)
            rows.append(row)
        proof.extend(traces)
        R.cam.clear()
    print('projected',sc,len(rows),flush=True)
    return rows,proof
def report(tag):
    raw=ev.read_csv(met/f'p11_{tag}_views.csv')
    assert len(raw)==(761 if tag.startswith(('F5','F8')) else 3044)
    ref={}
    for sc in v.SC:ref.update(audit.reference(sc))
    groups=stat8.indexed(ref)
    rows={(r['teacher'],audit.key(r)):r for r in raw}
    assert len(rows)==len(raw)
    if tag in ('Z','WZ'):
        known=ev.read_csv(v.MET/f'g10_{tag}_views.csv')
        for r in known:
            q=rows[r['teacher'],audit.key(r)]
            for k in ['n','picked','sha256','px','gt_px','fp','fn','bleed','coverage','iou']:assert q[k]==r[k],(k,q,r)
        print('reference replay exact',tag,len(known))
    teachers=tuple(t for t in T if any(r['teacher']==t for r in raw));stats=[]
    for t in (*teachers,'mean'):
        tt=[t]if t!='mean'else teachers
        x={k:np.asarray([[float(rows[m,i][k]or 0)for i in ref]for m in tt])for k in ('iou','recall','precision','fp','fn','bleed','px','gt_px','coverage','n','ms','cpu_ms','layers','blocked')}
        for grp,ix in groups.items():
            def mean(k):return float(np.mean(x[k][:,ix]))
            def count(k):return int(np.sum(x[k][:,ix]))
            stats.append(dict(teacher=t,method=tag,group=grp,n=len(ix),iou=mean('iou'),precision=mean('precision'),
               recall=mean('recall'),fp=count('fp'),fn=count('fn'),bleed=count('bleed') if grp.startswith('scan')else '',
               px=count('px'),gt_px=count('gt_px'),coverage=mean('coverage'),points=mean('n'),layers=mean('layers'),
               blocked=mean('blocked'),ms=mean('ms'),cpu_ms=mean('cpu_ms'),p50=float(np.median(x['ms'][:,ix])),p95=float(np.percentile(x['ms'][:,ix],95))))
    audit.save_csv(met/f'p11_{tag}.csv',stats)
    for grp in ['all','small','large','B','horse','garden','scan24','scan97']:
        print(tag,grp,*[f"{r['iou']*100:.2f}"for r in stats if r['group']==grp],flush=True)
def run(tags):
    S=ev._runtime()
    torch.cuda.set_per_process_memory_fraction(2500*2**20/torch.cuda.get_device_properties(0).total_memory)
    rows=[];proof=[]
    with torch.no_grad():
        for sc in v.SC:
            with tempfile.TemporaryDirectory()as d:
                r,pf=score(sc,S,tags,Path(d))
            rows.extend(r);proof.extend(pf)
            gc.collect();torch.cuda.empty_cache()
    for tag in tags:
        selected=[r for r in rows if r['method']==tag]
        audit.save_csv(met/f'p11_{tag}_views.csv',selected)
        pf=[r for r in proof if r['tag']==tag]
        if pf:audit.save_csv(met/f'p11_{tag}_proof.csv',pf)
        report(tag)
    print('peak allocated/reserved MiB',*(x()/2**20 for x in [torch.cuda.max_memory_allocated,torch.cuda.max_memory_reserved]))
if __name__=='__main__':
    if sys.argv[1]=='report':
        for tag in sys.argv[2:]:report(tag)
    else:run(sys.argv[1:])
