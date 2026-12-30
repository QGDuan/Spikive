"""Diagnostic of three nuisance directions on frozen 3D semantic features.
Transforms have no fitted parameters, and no access to the object annotations."""
from native10_eval import *
from collections import defaultdict
def features(codes,vectors,ids):
    c=codes[ids]; positive=np.bincount(c,minlength=len(vectors)+1)[1:].astype('f4')
    if not np.any(positive):return {}
    # Equal weight per activated node, per distinct code or per effective cross section.
    v=unit(positive@vectors)
    full=np.bincount(codes,minlength=len(vectors)+1)[1:].astype('f4')
    rest=unit((full-positive)@vectors)
    cap=np.minimum(positive,positive.sum()/np.sum(positive>0))
    return {'mean':v, 'mean_distinct':unit((positive>0)@vectors),'cap':unit(cap@vectors),
        'remove_context':unit(v-v.dot(rest)*rest),'difference':unit(v-rest)}
def report(tag):
    fixture=json.loads((root/'ray/examples6.json').read_text())
    prompts=list(csv.DictReader((root.parent/'gsn-online/metrics/archive_replay_relief.csv').open(encoding='utf-8-sig')))
    text=np.load(model/'radio_text.npz')['emb']
    results=[]
    for sc,items in fixture.items():
        queries=[r for r in prompts if r['scene']==sc]
        fields=np.load(root/f'general10/ids/{sc}_radio_{tag}.npz')
        offsets=fields['offsets']
        codes,x=bank(sc)
        for i,q in enumerate(queries):
            if q['direction']!='A' or int(q['click'])!=0:continue
            obj=next(z for z in items if z['idx']==int(q['idx']))
            ids=fields['ids'][offsets[i]:offsets[i+1]]
            pred={k:(-(text@v)).argsort()+1 for k,v in features(codes,x,ids).items()}
            target=assign(obj['name'])
            if not target:continue
            for key,rank in pred.items():
                results.append(dict(scene=sc,idx=q['idx'],method=key,target=target,top=rank[0],rank=np.where(rank==target)[0][0]+1))
    for key in sorted(set(x['method']for x in results)):
        rows=[x for x in results if x['method']==key]
        s=defaultdict(list)
        for x in rows:s[x['scene']].append(x['rank']==1)
        print(key,'N',len(rows),'R@1',sum(x['rank']==1 for x in rows),'R@3',sum(x['rank']<=3 for x in rows),'macro',round(np.mean([np.mean(f)for f in s.values()]),4))
    with (root/f'metrics/native10_context_{tag}.csv').open('w',encoding='utf-8-sig')as f:
        out=csv.DictWriter(f,fieldnames=list(results[0]));out.writeheader();out.writerows(results)
if __name__=='__main__':report(sys.argv[1])
