"""Post-hoc audit only. No labels are imported by the matrix-fitting code."""
from s11_data import *
import ast
from collections import defaultdict
def archived_names():
    # Reuse the same partial vocabulary mapping as V10, retaining unknown labels.
    tree=ast.parse((V/'code/native10_eval.py').read_text())
    names=ast.literal_eval(next(q.value for q in tree.body if isinstance(q,ast.Assign) and q.targets[0].id=='MATCH'))
    return {(s,e['idx']):(e['name'],9 if e['name'].startswith('窗 ')else names.get(e['name'],0)) for s,examples in read(V/'ray/examples6.json').items()for e in examples}
def all_queries():
    return table(V.parent/'gsn-online/metrics/archive_replay_relief.csv')
def clicked(s,t,tag):
    root=V/'general10/ids'if tag in ('Z','WZ')else Path(os.getenv('P11_IDS','/dev/shm/gsn11/pulse/ids'))
    p=root/f'{s}_{t}_{tag}.npz'
    if tag not in ('Z','WZ') and (LOG/'p11_ids'/p.name).is_file():p=LOG/'p11_ids'/p.name
    with np.load(p)as f:
        ids=f['ids'];ix=f['offsets'];seeds=f['seeds']
    q=[row for row in all_queries() if row['scene']==s]
    assert len(ix)==len(q)+1 and ix[0]==0 and ix[-1]==len(ids)
    result=[]
    for i,r in enumerate(q):
        if r['direction']=='A' and int(r['click'])==0:
            chosen=ids[ix[i]:ix[i+1]]
            result.append((int(r['idx']),int(seeds[i]),chosen))
    return result
def pool(x,ids):
    feats=x[ids];y=feats[np.any(feats!=0,1)]
    return y.mean(0,dtype='f8')if len(y) else np.zeros(32),len(y)
def native(data,ids):
    idx,bank=data
    c=idx[ids];seen=(c>0).sum()
    return unit(np.bincount(c,minlength=len(bank))@bank),int(seen)
def score(s,t,source,tag,method,idx,seed,ids,observed,z,other):
    scores=words@z;order=np.argsort(-scores)
    pred=order[0]+1 if observed else 0
    cosine=float(scores[order[0]])if observed else np.nan
    gap=cosine-float(scores[order[1]])
    alt=unit(z-(z@other)*other)
    scores2=words@alt;order2=np.argsort(-scores2)
    key,gt=NAMES[s,idx]
    return dict(scene=s,idx=idx,seed=seed,teacher=t,selection=source,graph=tag,method=method,n=len(ids),seen=observed,cosine=cosine,gap=gap,name=key,expected=labels[str(gt)]['zh']if gt else '',pred=labels[str(pred)]['zh'],top5='|'.join(labels[str(i+1)]['zh']for i in order[:5])if observed else '',rank=int(np.where(order==gt-1)[0][0])+1 if gt and observed else 0,alt_rank=int(np.where(order2==gt-1)[0][0])+1 if gt and observed else 0)
def summary(rows):
    stats=defaultdict(list)
    for row in rows:
        stats[row['teacher'],row['selection'],row['graph'],row['method']].append(row)
    out=[]
    for (t,src,tag,mode),allrows in stats.items():
        assert len(allrows)==60
        valid=[r for r in allrows if r['expected']]
        assert len(valid)==56
        for which,rr in [('all',valid),('without_scan24',[r for r in valid if r['scene']!='scan24'])]+[(s,[r for r in valid if r['scene']==s])for s in SC]:
            ns={k:sum(0<r['rank']<=k for r in rr) for k in (1,3,5)}
            alt=sum(r['alt_rank']==1 for r in rr)
            out.append(dict(teacher=t,selection=src,graph=tag,method=mode,scene=which,n=len(rr),seen=sum(r['seen']>0 for r in rr),top1=ns[1],top3=ns[3],top5=ns[5],removed_context=alt))
    return out
words=np.load(V/'models/radio_text.npz')['emb']
labels=read(V/'code/native10_vocab.json')
NAMES=archived_names()
assert words.shape==(159,1152)
def evaluate(tag,tests=('local','transfer','naive'),from_web=None):
    web=tag=='WZ' if from_web is None else from_web
    rows=[]
    for s in SC:
        data=radio(s,web);pool_mean=np.bincount(data[0],minlength=len(data[1]))@data[1]
        for t in (*TE,'radio'):
            if t!='radio':
                x=field(s,t,web)
                means=x.sum(0,dtype='f8');count=np.any(x,1).sum()
                ws={kind:unroll(((M if kind=='local' else M/kind)/f'{s}-{t}.bin').read_bytes())for kind in tests}
            for source in ['own','shared_sam1','seed']:
                q=clicked(s,t if source=='own'else 'sam1',tag)
                for i,seed,ids in q:
                    if source=='seed':ids=np.array([seed])if seed>=0 and seed<source_n(s)else np.array([],dtype=int)
                    if t=='radio':
                        z,n=native(data,ids);other=unit(pool_mean-np.bincount(data[0][ids],minlength=len(data[1]))@data[1])
                        rows.append(score(s,t,source,tag,'native',i,seed,ids,n,z,other))
                    else:
                        mu,n=pool(x,ids)
                        for mode,W in ws.items():
                            z=unit(W[0]+mu@W[1:]) if n else np.zeros(1152)
                            other=unit((count-n)*W[0]+(means-n*mu)@W[1:])
                            rows.append(score(s,t,source,tag,mode,i,seed,ids,n,z,other))
    csvout(tag+'_clicks',rows)
    stats=summary(rows);csvout(tag+'_summary',stats)
    for r in stats:
        if r['scene']=='all' and r['selection']=='own':print(tag,r['teacher'],r['method'],r['top1'],r['top3'],r['removed_context'],flush=True)
def source_n(s):return source(s,'sam1')['n']
if __name__=='__main__':
    for tag in sys.argv[1:]:evaluate(tag)
