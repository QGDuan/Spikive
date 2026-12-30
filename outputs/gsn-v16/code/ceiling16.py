"""Account for every GT pixel after blind decoding. Membership via strongest ID only."""
from run16 import *
from collections import defaultdict
import gzip
cats=['silent_possible','touched_stop','touched_wait','same','cross','terminal','seed','invalid','silent_impossible','uncovered']
def run(s,t):
    name=job(s,t);q=json.loads((E/f'blind/in/{name}_U16.json').read_text())
    with tempfile.TemporaryDirectory(dir=R/'tmp')as f:
        d=Path(f);rec=build(s,t,'U16',dict(U16='groupspread'),d,None)
        (d/'meta.json').write_text(json.dumps(dict(rec,rows=q['rows'])))
        subprocess.run(['node','--v8-pool-size=1',Z/'code/ceiling16.cjs',d],check=True)
        with gzip.open(Z/f'eval/blind/views/{name}_U16.csv.gz','rt',encoding='utf-8-sig')as g:ref=[r for r in csv.DictReader(g)if r['source']=='True']
        assert [r['id_sha']for r in ref]==json.loads((d/'U16.checks').read_bytes())
        st=np.memmap(d/'U16.states','u1','r',shape=(len(ref),rec['n']))
        parent=np.fromfile(d/'parent','<i4')
        gt={};out=[]
        for i,r in enumerate(ref):
            view,idx=int(r['src']),int(r['idx'])
            if idx not in gt:
                with np.load(RUN/f'rbf/evaluation/{s}_{idx}_{view}.npz')as p:mask=p['gt'].astype(bool)
                ids=np.load(E/f'maps/{name}_U16_{view}.npy',mmap_mode='r')[mask]
                gt[idx]=(parent[ids[ids>=0]],int((ids<0).sum()))
            g,none=gt[idx];v=np.bincount(st[i][g],minlength=9)
            assert int(v[3:7].sum())==int(r['web_px'])-int(r['web_fp']) and v.sum()+none==int(r['gt_px'])
            out.append(dict(scene=s,teacher=t,idx=idx,name=r['name'],size=r['size'],q=i,click=int(r['click']),x=r['x'],y=r['y'],src=view,
                 **{k:float(val)/int(r['gt_px'])for k,val in zip(cats,[*v,none])}))
        print('ok',name);return out
if __name__=='__main__':
    with ThreadPoolExecutor(5)as pool:rows=sum(pool.map(lambda p:run(*p),[(s,t)for s in SCENES for t in FIELDS]),[])
    dump(Z/'metrics/ceiling-clicks.csv',rows)
    summary=[]
    def add(label,rs):
        a={k:sum(x[k]for x in rs)/len(rs)for k in cats}
        assert abs(sum(a.values())-1)<1e-9
        summary.append(dict(target=label,n=len(rs),hit=sum(a[k]for k in cats[3:7]),**a))
    for kind in ('large','small','dtu'):add(kind,[r for r in rows if r['size']==kind])
    for s,i,title in sorted({(r['scene'],r['idx'],r['name'])for r in rows}):
        add(s+' '+title,[r for r in rows if r['scene']==s and r['idx']==i])
    dump(Z/'metrics/ceiling.csv',summary)
