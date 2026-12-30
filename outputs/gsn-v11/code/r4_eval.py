"""Post-hoc audit of identical center clicks on native and 16-level browser fields.

No class indices from this file are used during training. The denominator of the
class check is limited to 56/60 previously mapped labeled clicks per teacher.
"""
import os,json,sys,hashlib,csv,argparse,zlib
from pathlib import Path
import numpy as np
from r4_sem import field,unpack,R,SC,out,table,sha,read,D
from s11_data import unit
LOG=R/'metrics'
TE=('sam1','sam2','dinov3','radio')
def csvout(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def arrays(scene,teacher,base,keylist):
    m=read(base/'manifest.json')[f'{scene}-{teacher}']
    stream=b''.join((base/k).read_bytes()for k in m['parts'])
    assert sha(stream)==m['sha']
    raw=zlib.decompress(stream)
    assert len(raw)==m['raw']
    result=[]
    for k in keylist:
        offset,t,n,tr=m['map'][k];w=np.dtype(t).itemsize
        a=np.frombuffer(raw,'u1',n*w,offset)
        if tr:a=a.reshape(w,n).T.copy()
        result.append(a.view(t).ravel())
    return m,result
def web(sc,t,q,data):
    base=R/'ray/data10'
    _,(order,)=arrays(sc,'gs',base,['order'])
    m,(book,codes,head)=arrays(sc,t,base,['books','codes','readout'])
    assert head.tobytes()==data and sha(head)==m['mlpSha']
    assert q['feature_sha']==m['featureSha'] and q['ply_sha']==m['plySha']
    assert len(order)==q['n'] and m['levels']==16 and len(codes)==16*len(order)
    x=np.zeros((len(order),32),'f4')
    for b,k in zip(book.view('<f2').reshape(16,256,32).astype('f4'),codes.reshape(16,-1)):
        x+=b[k]
    y=np.zeros_like(x)
    y[order]=unit(x.astype('f8')).astype('f4')
    return y
def pool(x,ids):
    a=x[ids];a=a[np.any(a,1)]
    if not len(a):return np.zeros(32),0
    return a.mean(0,dtype='f8').astype('f4').astype('f8'),len(a)
def predictor(UW,mu,n):
    if not n:return np.zeros(1536)
    U,W=UW
    return unit(W[0]+mu@W[1:33]+np.maximum(0,U[0]+mu@U[1:])@W[33:])
def run(tag,folder,vocab,webmode,output):
    names=table(LOG/'s11_audit_names.csv')
    queries=table(R.parent/'gsn-online/metrics/archive_replay_relief.csv')
    labels=read(R.parent/'gsn-v10/code/native10_vocab.json')
    meta=read(out/'index.json')
    assert len(meta)==32
    b=vocab.read_bytes()
    assert sha(b)==read(vocab.with_suffix('.json'))['sha']
    words=np.frombuffer(b,'<f4').reshape(159,1536)
    rows=[];allsets={}
    for sc in SC:
        qq=[x for x in queries if x['scene']==sc]
        for t in TE:
            q,x=field(sc,t)
            key=sc+'-'+t
            assert q['ply_sha']==meta[key]['plySha'] and q['feature_sha']==meta[key]['featureSha']
            data=(out/(key+'.bin')).read_bytes()
            assert sha(data)==meta[key]['sha']
            if webmode:x=web(sc,t,q,data)
            models={'release':unpack(data),'raw':unpack((out/'raw'/(key+'.bin')).read_bytes())}
            with np.load(folder/f'{sc}_{t}_{tag}.npz')as archive:
                seeds,ids,off=archive['seeds'],archive['ids'],archive['offsets']
            assert len(qq)==len(seeds)==len(off)-1 and off[0]==0 and off[-1]==len(ids)
            for k,z in enumerate(qq):
                if z['direction']!='A' or int(z['click'])!=0:continue
                idx=int(z['idx']);seed=int(seeds[k])
                name=next(a for a in names if a['scene']==sc and int(a['idx'])==idx)
                gt=int(name['label'])
                active=ids[off[k]:off[k+1]]
                saved=f'{sc}-{idx}-{t}'
                allsets[saved]=active.astype('<u4')
                allsets[saved+'-seed']=np.array([seed],'<i4')
                for mode in ['release','raw','seed']:
                    ix=active if mode!='seed' else np.array([seed],int) if 0<=seed<len(x) else np.array([],int)
                    mu,n=pool(x,ix)
                    vector=predictor(models['raw'if mode=='raw'else 'release'],mu,n)
                    scores=words@vector
                    order=np.argsort(-scores)+1 if n else []
                    pred=int(order[0]) if n else 0
                    hit=int(np.where(order==gt)[0][0]+1) if n and gt else 0
                    rows.append(dict(scene=sc,teacher=t,idx=idx,name=name['name'],target=gt,expected=labels[str(gt)]['zh'] if gt else '',
                        seed=seed,method=mode,tag=tag,rank=hit,seen=n,count=len(ix),prediction=labels[str(pred)]['zh'],predicted=pred,
                        cosine=float(scores[pred-1]) if n else '',top5='|'.join(labels[str(i)]['zh']for i in order[:5])))
    stats=[]
    assert len(rows)==720 and len(allsets)==480
    for t in (*TE,'all'):
        for sc in ('all','without_scan24',*SC):
            for method in ('release','raw','seed'):
                q=[r for r in rows if (t=='all'or r['teacher']==t)and (sc=='all'or r['scene']==sc or (sc=='without_scan24'and r['scene']!='scan24')) and r['target']and r['method']==method]
                stats.append(dict(teacher=t,scene=sc,tag=tag,mode=method,n=len(q),seen=sum(r['seen']>0 for r in q),
                       **{f'top{i}':sum(0<r['rank']<=i for r in q)for i in [1,3,5]}))
    for r in stats:
        if r['scene']=='all' and (r['mode']=='release' or r['teacher']=='all'):print(r,flush=True)
    csvout(output/f'r4_{tag}_summary.csv',stats)
    csvout(output/f'r4_{tag}_clicks.csv',rows)
    np.savez_compressed(output/f'r4_{tag}_id_sets.npz',**allsets)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='U0release')
    p.add_argument('--ids',default=LOG/'p11_ids',type=Path)
    p.add_argument('--vocab',default=out/'vocabulary.bin',type=Path)
    p.add_argument('--web',action='store_true')
    p.add_argument('--output',default=LOG,type=Path)
    a=p.parse_args()
    run(a.tag,a.ids,a.vocab,a.web,a.output)
