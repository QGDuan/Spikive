"""Post-sampling graph integrity check against WZ graph hashes only."""
from t11pilot import *
import csv

def main():
    with (root/'metrics/w10proof_Z.csv').open(encoding='utf-8-sig')as f:
        archived={(r['scene'],r['teacher']):r for r in csv.DictReader(f)}
    assert len(archived)==32
    rows=[]
    for k in sorted(archived):
        q=dst/'_'.join(k)
        h=json.loads(q.with_suffix('.json').read_text())
        for c in ('n','local','relay'):assert str(h[c])==archived[k][c], (k,c)
        with np.load(q.with_suffix('.npz'))as z:
            assert set(z.files)=={'seeds','row','ids'}
            p,row,ids=(z[x]for x in ('seeds','row','ids'))
            assert p.dtype==ids.dtype=='<i4' and row.dtype=='<i8'
            assert len(np.unique(p))==len(p)==h['count']
            assert np.array_equal(ids[row[:-1]],p)
            assert row[-1]==len(ids) and row[0]==0 and (np.diff(row)>0).all()
            for c,x in zip(('seeds','row','ids'),(p,row,ids)):assert digest(x)==h[c]
            n=h['n']
            pulse=np.bincount(ids,minlength=n)
            assert len(pulse)==n
            rows.append(h|dict(covered=int((pulse>0).sum()),mean_count=len(ids)/n,graph_equal=True))
    name=os.getenv('T11_AUDIT','t11proof.csv')
    fpath=here.parent/'metrics'/name
    with fpath.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print('Checked WZ local and relay hashes for all 32 model/scene pairs')
    for field in ['count','events','singletons','covered','n','valid']:
        print(field,sum(x[field]for x in rows))
if __name__=='__main__':main()
