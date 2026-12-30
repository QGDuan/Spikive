"""Check disjoint CSR prompt batches and summarize activity coverage without test data."""
from t11pilot import digest,here,Path,np,json,os
import csv

def verify(key):
    sc,teacher=key.split('_')
    data=[];all_seeds=[]
    for env,dirname,offset,count in [('T11_BASE','learn',0,2048),('T11_EXTRA','extra',2048,6144)]:
        base=Path(os.getenv(env,'/dev/shm/gsn11/'+dirname))
        h=json.loads((base/f'{key}.json').read_text())
        n=h['n']
        assert h['count']==count and h.get('skip',0)==offset
        if not offset:graph=h
        for k in ('n','valid','Ply','asset','worker','stop','reliability','local','relay'):assert h[k]==graph[k]
        with np.load(base/f'{key}.npz')as z:
            seeds,row,ids=z['seeds'],z['row'],z['ids']
            all_seeds.append(seeds)
            assert digest(ids)==h['ids'] and digest(row)==h['row'] and digest(seeds)==h['seeds']
            assert np.array_equal(ids[row[:-1]],seeds)
            fired=np.bincount(ids,minlength=n)
            assert len(fired)==n
            # Remove the deterministic self-firing of every seed.
            other=fired.copy()
            other[seeds]-=1
            assert (other>=0).all()
            data.append((fired,other))
    assert len(np.unique(np.concatenate(all_seeds)))==8192
    result=dict(scene=sc,teacher=teacher,n=n,valid=h['valid'],seeds=digest(np.concatenate(all_seeds)),intersection=0)
    pair=tuple(x+y for x,y in zip(*data))
    for stage,(fired,other) in zip(['initial','extra','combined'],[*data,pair]):
        for c,v in dict(events=int(fired.sum()),active=int((fired>0).sum()),nonseed=int((other>0).sum()),nonseed2=int((other>=2).sum()),nonseed8=int((other>=8).sum())).items():
            result[stage+'_'+c]=v
    return result

if __name__=='__main__':
    out=here.parent/'metrics'
    with (out/'t11proof.csv').open(encoding='utf-8-sig')as fp:
        rows=[verify(t['scene']+'_'+t['teacher'])for t in csv.DictReader(fp)]
    assert len(rows)==32
    for sc in {r['scene'] for r in rows}:assert len({r['seeds'] for r in rows if r['scene']==sc})==1
    with (out/'t11coverage.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,list(rows[0]));w.writeheader();w.writerows(rows)
    for k in list(rows[0])[2:]:
        if k!='seeds':print(k,sum(r[k]for r in rows))
