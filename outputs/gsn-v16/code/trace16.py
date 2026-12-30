"""Exact state-transition decomposition under peak-ID membership. Diagnostics after locking."""
from run16 import *
import gzip
def one(s,t):
    name=job(s,t);ver='U16'
    q=json.loads((E/f'blind/in/{name}_U16.json').read_bytes())
    rows=[r for r in read(Z/'eval/query16.csv') if r['scene']==s]
    methods=dict(M16='groupmean',U16='groupspread')
    with tempfile.TemporaryDirectory(dir=R/'tmp')as p:
        d=Path(p)
        rec=build(s,t,ver,methods,d,None)
        (d/'meta.json').write_text(json.dumps(dict(rec,rows=q['rows'])))
        subprocess.run(['node','--v8-pool-size=1',Z/'code/trace16.cjs',d],check=True)
        a=[]
        for k in methods:
            checks=json.loads((d/(k+'.checks')).read_bytes())
            ref=json.loads((Z/f'metrics/proof/{name}_{k}.json').read_bytes())['trace']['rec']
            assert [r['sha']for r in ref]==checks
            st=np.memmap(d/(k+'.states'),'u1','r',shape=(len(ref),rec['n']))
            for i,r in enumerate(ref):
                hist=np.bincount(st[i],minlength=8)
                assert hist[1:6].tolist()==[r.get(v,0)for v in ('stop','wait','same','cross','terminal')]
            a.append(st)
        pmap=np.fromfile(d/'parent','<i4')
        table=[];cache={};gt={};counts=[]
        states=['untouched','stop','wait','same','cross','terminal','seed','invalid']
        # Codes 3..6 are selected. Pair indices encode initial and final state.
        for i,(q0,r) in enumerate(zip(q['rows'],rows,strict=True)):
            view=int(r['src']);idx=int(r['idx'])
            assert i==int(r['q'])and view==q0['src']and (q0['x'],q0['y'])==(int(r['x']),int(r['y']))
            if view not in cache:
                ids=np.load(E/f'maps/{name}_U16_{view}.npy',mmap_mode='r')
                m=np.where(ids<0,-1,pmap[ids])
                cache[view]=(m,np.bincount(m[m>=0],minlength=rec['n']))
            ids,h=cache[view]
            if idx not in gt:
                with np.load(RUN/f'rbf/evaluation/{s}_{idx}_{view}.npz')as f:mask=f['gt'].astype(bool)
                u=ids[mask];gt[idx]=(np.bincount(u[u>=0],minlength=rec['n']),mask.sum())
            g,area=gt[idx]
            k=a[0][i]*8+a[1][i];pos=np.bincount(k,weights=g,minlength=64);neg=np.bincount(k,weights=h-g,minlength=64)
            info={k:r[k]for k in ('scene','name','idx','size','click','x','y','src')};info.update(teacher=t,area=area)
            chosen=(k//8>=3)&(k//8<=6);new=(k%8>=3)&(k%8<=6)
            counts.append(dict(info,old_tp=g[chosen].sum(),old_fp=(h-g)[chosen].sum(),new_tp=g[new].sum(),new_fp=(h-g)[new].sum()))
            for pair in np.flatnonzero(pos+neg):
                u,v=divmod(pair,8);start=3<=u<=6;end=3<=v<=6
                if start==end:continue
                table.append(dict(info,before=states[u],after=states[v],op='add' if end else 'remove',tp=int(pos[pair]),fp=int(neg[pair])))
        print('replayed',name,len(rows)*2)
        return table,counts
def main():
    with ThreadPoolExecutor(4)as workers:
        groups=list(workers.map(lambda x:one(*x),[(s,t)for s in SCENES for t in FIELDS]))
    details=[v for a,_ in groups for v in a];checks=[v for _,a in groups for v in a]
    dump(Z/'metrics/transitions.csv',details);dump(Z/'metrics/membership.csv',checks)
    stats=[]
    for group in ['main','large','small','dtu']:
        part=lambda v:v['size']==group or group=='main' and v['size']!='dtu'
        ins=[q for q in checks if part(q)]
        n=len(ins)
        delta=sum(float(i['new_tp']-i['old_tp'])/i['area']for i in ins)/n
        for op in ['add','remove']:
            for state in ['untouched','stop','wait','invalid']:
                sub=[q for q in details if part(q)and q['op']==op and q['before' if op=='add' else 'after']==state]
                stats.append(dict(group=group,op=op,nonfiring_state=state,n=n,recall_points=100*sum(x['tp']/x['area']for x in sub)/n,positive_pixels=sum(x['tp']for x in sub),negative_pixels=sum(x['fp'] for x in sub)))
        assert abs(sum(r['recall_points']*(1 if r['op']=='add'else -1)for r in stats if r['group']==group)-100*delta)<1e-8
    dump(Z/'metrics/pathways.csv',stats)
if __name__=='__main__':main()
