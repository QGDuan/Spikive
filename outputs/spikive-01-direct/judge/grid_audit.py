"""Independently match the actual mask-grid source population to historic click IDs."""
from analysis import B,J,R,read,save,np,pd,hd
import sys
sys.path.insert(0,str(J.parent/'code'))
import base as code
def main():
    test=pd.read_csv(B/'orders.csv')
    rows=[];rc=[]
    for scene,s in test.groupby('scene'):
        assert len(s)==s.seed.nunique()
        meta=read(J.parent/f'fit/{scene}.json')
        bind=read(B/f'base/{scene}.json')['binding']
        for k,spec in [('xyz','xyz'),('f','feature'),('adj','adj')]:
            assert meta['data'][k]==bind[spec]
        p,g,ids=code.labels(scene)
        assert list(map(list,ids))==meta['grid']
        assert meta['physical']==[code.sha(p[k])for k in ['seeds','yes','den']]
        assert not set(s.seed)&set(p['seeds'])
        q=np.concatenate([block[0]for block in g])
        eligible=np.unique(q)
        assert len(q)==meta['prompts']
        ev=np.isin(s.seed,eligible)
        print(scene,len(q),len(eligible),len(s),ev.sum(),flush=True)
        rows.append(dict(scene=scene,shots=len(s),eligible=len(eligible),n=len(q),overlap=int(ev.sum())))
        rc.append(s[['batch','scene','i','seed']].assign(train_grid_seed=ev.astype(int)))
    df=pd.concat(rc)
    save(pd.DataFrame(rows),J,'grid_counts.csv');save(df,J,'grid.csv')
    print('Full training population',pd.DataFrame(rows).sum(numeric_only=True).to_dict())
if __name__=='__main__':main()
