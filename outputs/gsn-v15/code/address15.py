"""Measure address ambiguity independently of the query on the very same new geometry.
Use the strongest-ID mapping only for these post-hoc oracle ceilings. No GT threshold is saved.
"""
from data15 import *
import gzip,subprocess,tempfile,time
from scipy.spatial import cKDTree
sys.path.insert(0,str(Z/'history'))
import ceiling15 as ceiling
import common15 as common
dest=Z/'address';dest.mkdir(exist_ok=True)
def prefix(score,a,b,area):
    keep=(score>=0)&(a+b>0)
    idx=np.flatnonzero(keep)
    ix=idx[np.argsort(-score[idx],kind='stable')]
    final=np.flatnonzero(np.diff(score[ix],append=-2))
    return float(np.max((np.cumsum(a[ix])/(area+np.cumsum(b[ix])))[final],initial=0))
def work(sc,t):
    tag=job(sc,t);cams,n=ceiling.load_maps(sc,t,'U15')
    q=common.queries(sc)
    ray=common.TMP/f'in/{tag}_U15.json'
    m=json.loads(ray.read_text())
    picked=[i for i,z in enumerate(q)if z['split']=='fresh']
    m['rows']=[m['rows'][i]for i in picked]
    assert all(z['seed']>=0 for z in m['rows'])
    h,A=ply(Z/f'ply/{sc}/{t}.ply');xyz=A[:,:3].copy()
    adj=cKDTree(xyz).query(xyz,k=13,workers=2)[1].astype('<u4')
    keep=adj!=np.arange(n)[:,None];keep[:,-1]=keep[:,:-1].sum(1)<12
    adj=adj[keep].reshape(n,12);result=[]
    for ver in ('F15','U15'):
        with tempfile.TemporaryDirectory()as d:
            d=Path(d);adj.tofile(d/'adj')
            (d/'in.json').write_text(json.dumps(m))
            if ver=='U15':
                with np.load(Z/f'pulse/models/{tag}.npz')as z:
                    z['gain'].tofile(d/'gain');z['codes'].tofile(d/'codes');(d/'link.json').write_text(str(z['link']))
            else:np.load(Z/f'ply/{sc}/{t}.parent.npy').tofile(d/'parent')
            subprocess.run(['node',Z/'code/address15.cjs',sc,t,ver,d,d/'in.json'],check=True)
            codes=np.fromfile(d/'codeIDs',dtype='<u2')
            assert len(codes)==n and codes.max()<2048
            records=json.loads((d/f'{ver}r.json').read_text())['rec']
            # Only after decoder commit load reference frames and masks.
            if ver=='U15':
                with gzip.open(Z/f'history/views/{tag}_U15.csv.gz','rt',encoding='utf-8-sig')as f:
                    ref={int(z['q']):z for z in csv.DictReader(f) if z['source']=='True' and z['method']=='U15r'}
            prev=None
            for k,i in enumerate(picked):
                z=q[i];idx=z['idx'];v=z['src'];seed=m['rows'][k]['seed']
                assert seed==cams[v][z['y'],z['x']]==records[k]['seed']
                score=np.fromfile(d/f'{k}.static',dtype='<f8');post=np.fromfile(d/f'{k}.query',dtype='<f4')
                assert len(score)==n and len(post)==2048
                if ver=='U15':assert ref[i]['id_sha']==records[k]['sha']
                if prev!=(idx,v):
                    gt=common.truth(sc,idx,v);area=int(gt.sum())
                    a=ceiling.flatten(cams[v][gt],n);b=ceiling.flatten(cams[v][~gt],n)
                    ai=np.bincount(codes,weights=a,minlength=2048);bi=np.bincount(codes,weights=b,minlength=2048)
                    id_limit=ceiling.best(a,b,area)
                    code_limit=ceiling.best(ai,bi,area)
                    assert id_limit>=code_limit-1e-8
                    prev=(idx,v)
                fast=score>=.5;fast[seed]=True
                ids=np.flatnonzero(fast).astype('<i4')
                assert sha(np.r_[np.int32(seed),ids[ids!=seed]])==records[k]['sha']
                nfg,nout=ai[codes[seed]],bi[codes[seed]]
                result.append(dict(**z,teacher=t,variant=ver,seed=seed,id_limit=id_limit,code_limit=code_limit,
                    code_rank_limit=prefix(post,ai,bi,area),point_rank_limit=prefix(score,a,b,area),
                    static_forced=a[fast].sum()/(area+b[fast].sum()),seed_code_precision=nfg/(nfg+nout),seed_code_recall=nfg/area,
                    support=records[k]['N'],seed_code=int(codes[seed]),raw_post=float(post[codes[seed]]),seed_score=score[seed],id_sha=records[k]['sha']))
    dump(dest/f'{tag}.csv',result);print('DONE',tag,len(result))
if __name__=='__main__':
    todo=[(sc,t)for sc in SCENES for t in FIELDS if not (dest/f'{job(sc,t)}.csv').exists()]
    while todo:
        for sc,t in todo.copy():
            if not (Z/f'history/views/{job(sc,t)}_U15.csv.gz').exists():continue
            if not (Z/f'history/ceiling/{job(sc,t)}_U15.csv').exists() and ceiling.load_maps(sc,t,'U15')is None:continue
            work(sc,t);todo.remove((sc,t))
        if todo:time.sleep(4)
