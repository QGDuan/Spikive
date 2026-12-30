"""Label-free discrete consistency checks on exact U16 point families and sealed blind ID arrays."""
from pathlib import Path
import os,sys,json,hashlib,csv
import numpy as np
D=Path(__file__).resolve().parent
N=D.parents[1]
O=N.parent
P=Path(os.environ.get('PLY16','/dev/shm/gsn18/ply'))
IDS=Path(os.environ.get('IDS19','/dev/shm/gsn19/eval/blind/out'))
SCENES='scan97 scan24 room bonsai lounge horse garden truck'.split()
TEACHERS='sam1 sam2 dinov3 radio'.split()
def sha(a):return hashlib.sha256(a if isinstance(a,bytes) else np.ascontiguousarray(a)).hexdigest()
def obj(p):return json.loads(p.read_bytes())
def field(src,sc,t):
    file=src/sc/(t+'.ply');m=obj(file.with_suffix('.json'))
    x=np.memmap(file,mode='r',offset=m['header'],dtype='<f4',shape=(m['n'],110))
    assert m['scene']==sc and m['teacher']==t and file.stat().st_size==m['bytes']
    assert sha(x[:,61:93])==m['feature_sha']
    assert sha(x[:,:61])==m['geometry_sha']
    assert sha(np.memmap(file,mode='r',dtype='u1'))==m['ply_sha']
    return x,m
def parents(src,sc,t,m,n0):
    a=np.load(src/sc/(t+'.parent.npy'))
    assert sha(a)==m['parent_sha'] and len(a)==m['n']
    assert np.array_equal(a[:n0],np.arange(n0))
    assert a.min()==0 and a.max()==n0-1
    count=np.bincount(a)
    assert count.min()==1 and count.max()==2
    return a,count
def as_f(x):return x.astype(np.float64)
def write(name,rows):
    with (D/(name+'.csv')).open('x') as stream:
        w=csv.DictWriter(stream,list(rows[0]));w.writeheader();w.writerows(rows)
def split_diagnostic(sc,t):
    x,m=field(P,sc,t)
    old=obj(O/'gsn-v14/ply'/sc/(t+'.json'))
    n=old['n']
    assert m['source']==old['ply_sha'] and m['initial']==n
    a,count=parents(P,sc,t,m,n)
    z=np.ascontiguousarray(x[:,61:93])
    assert sha(z[:n])==old['feature_sha'] and np.array_equal(z[:n][a].view('u4'),z.view('u4'))
    fit=obj(N/f'metrics/fit/{sc}_{t}.json')
    assert fit['feature']==m['feature_sha'] and fit['parent']==m['parent_sha']
    b=a[n:];d=np.linalg.norm(as_f(x[n:,:3])-as_f(x[b,:3]),axis=1)
    sca=np.exp(as_f(x[:,55:57]))
    radii=np.sqrt(sca[:,0]*sca[:,1])
    rho=d/(.5*(radii[n:]+radii[b]))
    op=1/(1+np.exp(-as_f(x[:,54])))
    p=op[b];q=op[n:]
    # Diagnostic only, as if each measured pair were peak-coincident.
    combined=p+(1-p)*q
    grid=dict(scene=sc,teacher=t,n0=n,total=len(x),pairs=len(b),coincident=int((d==0).sum()),
        moved=int((d>0).sum()),changed_features=0,dist_median=float(np.median(d)),dist_normalized_median=float(np.median(rho)),
        dist_normalized_p95=float(np.percentile(rho,95)),peak_product_mean=float((p*q).mean()),
        peak_sum_mean=float((p+q).mean()),peak_union_mean=float(combined.mean()),peak_gt_one=int((p+q>1).sum()),
        feature=m['feature_sha'],raw=old['feature_sha'],parent=m['parent_sha'],ply=m['ply_sha'])
    def normalized(v):
        return v/np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-20)
    unit=normalized(as_f(z[:n]))
    valid=np.linalg.norm(unit,axis=1)>0
    rows=[]
    for method in ('U18','U19'):
        tag=f'{sc}_{t}_{method}'
        file=IDS/(tag+'.npz')
        ref=obj(N/f'metrics/proof/{tag}.json')
        assert ref['model']['feature']==old['feature_sha'] and ref['model']['parent']==m['parent_sha']
        assert ref['model']['ply']==m['ply_sha']
        if '--replay-ids' not in sys.argv:assert ref['sha']==sha(file.read_bytes())
        with np.load(file) as archive:
            ids=archive['ids'];offsets=archive['offsets'];aliases=archive['aliases'];seeds=archive['seeds']
        assert ref['ids_sha']==sha(ids) and offsets[0]==0 and offsets[-1]==len(ids)
        assert len(aliases)==len(offsets)-1==len(ref['trace']['rec'])
        for i,(j,k)in enumerate(zip(offsets,offsets[1:])):
            selected=ids[j:k]
            assert len(selected)==len(np.unique(selected))
            rec=ref['trace']['rec'][i]
            assert rec['sha']==sha(selected) and rec['N']==len(selected)
            assert rec['seed']==seeds[i] and rec['aliases']==aliases[i]
            families,hits=np.unique(a[selected],return_counts=True)
            assert np.array_equal(hits,count[families])
            assert len(selected)-len(families)==aliases[i]
            members=a[selected]
            fam=families[valid[families]]
            members=members[valid[members]]
            if len(fam):
                # All three pool the same unit vectors. Only the measure changes.
                equal=unit[fam].mean(0)
                raw=unit[members].mean(0)
                mass=1./count[members]
                conserved=(unit[members].T@mass)/mass.sum()
                err=np.max(np.abs(equal-conserved))
                assert mass.sum()==len(fam) and err<2.e-12,(tag,i,err)
                l2=np.linalg.norm(raw-equal)
                den=np.linalg.norm(raw)*np.linalg.norm(equal)
                angle=np.rad2deg(np.arccos(np.clip(raw@equal/den,-1.,1.)))if den>0 else None
                split=unit[fam[count[fam]==2]]
                reconstructed=(len(fam)*equal+split.sum(0))/(len(fam)+len(split))
                assert np.max(np.abs(reconstructed-raw))<2.e-12
                share=(len(members)-len(fam))/len(fam)
            else:
                err=l2=angle=share=None
            rows.append(dict(scene=sc,teacher=t,method=method,q=i,seed=int(seeds[i]),ids=len(selected),parents=len(families),
                aliases=int(aliases[i]),partial=0,n_valid=len(members),parents_valid=len(fam),overweight=share,
                l2=l2,angle_deg=angle,inverse_count_max_abs=err,id_sha=sha(selected)))
    return grid,rows
def resample(sc,t):
    x,m=field(O/'gsn-v15/ply',sc,t)
    y,h=field(O/'gsn-v14/ply',sc,t)
    n=h['n']
    assert m['source']==h['ply_sha']
    a,count=parents(O/'gsn-v15/ply',sc,t,m,n)
    child=np.arange(n,len(x));base=a[n:]
    raw=y[:,61:93]
    f=x[:,61:93]
    unchanged=np.all(f.view('u4')==raw[a].view('u4'),axis=1)
    assert unchanged[count[a]==1].all()
    left=as_f(f[base]);right=as_f(f[child]);ref=as_f(raw[base])
    def norms(x):return np.linalg.norm(x,axis=1)
    both=(norms(left)>0)&(norms(right)>0)
    angle=np.rad2deg(np.arccos(np.clip((left[both]*right[both]).sum(1)/(norms(left[both])*norms(right[both])),-1.,1.)))
    err=norms(.5*(left+right)-ref)
    return dict(scene=sc,teacher=t,pairs=len(base),children_changed=int((~unchanged[n:]).sum()),
        sides_changed=int((~unchanged).sum()),different_pairs=int(np.any(left!=right,axis=1).sum()),
        split_mean_changed=int((err>1e-12).sum()),split_l2_sum=err.sum(),valid_pairs=int(both.sum()),angle_median=np.median(angle),
        angle_gt5=int((angle>5).sum()),angle_gt15=int((angle>15).sum()),feature=m['feature_sha'],parent=m['parent_sha'],original=h['feature_sha'])
if __name__=='__main__':
    if sys.argv[1]=='current':
        allrows=[];grids=[]
        for sc in SCENES:
            for t in TEACHERS:
                r,rows=split_diagnostic(sc,t)
                allrows.extend(rows);grids.append(r)
                print(sc,t,len(allrows),flush=True)
        assert len(allrows)==2400
        write('current',grids);write('queries',allrows)
    elif sys.argv[1]=='resample':
        groups=[]
        for sc in SCENES:
            for t in TEACHERS:
                groups.append(resample(sc,t))
                print(sc,t,len(groups),flush=True)
        write('reobserved',groups)
