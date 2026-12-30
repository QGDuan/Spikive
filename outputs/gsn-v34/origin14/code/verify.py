"""Post-training only. Layer-by-layer comparison against the original SAM2 W14 release."""
from pathlib import Path
import numpy as np, json,csv,hashlib,zipfile,sys,zlib
R=Path(__file__).resolve().parents[1];H=R.parent;O=H.parent
K=Path(sys.argv[1]);Q=Path(sys.argv[2]) if len(sys.argv)>2 else K/'proof'
V=O/'gsn-v14';X=O/'gsn-v12'
def sha(a):return hashlib.sha256(a if isinstance(a,bytes) else np.ascontiguousarray(a)).hexdigest()
def js(p):return json.loads(p.read_bytes())
def table(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def save(f,rows):
    with f.open('w',newline='',encoding='utf-8-sig')as o:
        w=csv.DictWriter(o,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def gain(root,m):
    obj=b''.join((root/'data10'/f).read_bytes()for f in m['parts'])
    assert sha(obj)==m['sha']
    raw=zlib.decompress(obj)
    def field(k):
        start,dt,n,tr=m['map'][k]
        a=np.frombuffer(raw,'u1',n*np.dtype(dt).itemsize,start)
        if tr:a=a.reshape(-1,n).T.copy()
        return a.view(dt).reshape(n)
    perm=field('perm');pos=np.argsort(perm)
    w=field('gain').reshape(2048,2048)[pos][:,pos]
    assert sha(w)==m['sourceW']
    return w
old=json.loads((V/'ray/boot12.js').read_text().split('=',1)[1].rstrip('\n;'))['packs']
new=js(K/'ray/learned.json')
views=table(Q/'views.csv');grids=table(K/'input/metrics/render9_extract_sam2.csv')
a=zipfile.ZipFile(X/'models/linked12.zip');b=zipfile.ZipFile(X/'metrics/self12_weights.zip')
train={(x['scene'],int(x['camera'])):x for x in table(X/'metrics/training_views.csv') if x['teacher']=='sam2'}
assert len(train)==120
rows=[];diff=[];witness={};plan=js(O/'gsn-features/plan.json')
assert len(new)==8
for key,pack in sorted(new.items()):
    sc=key.split('-')[0];tag=sc+'_sam2'
    hist=old[key];o=js(V/f'ply/{sc}/sam2.json');m=js(K/f'ply/{sc}/sam2.json')
    assert all(o[k]==m[k] for k in ('n','feature_sha','geometry_sha','ply_sha','header'))
    assert sha((K/f'ply/{sc}/sam2.ply').read_bytes())==m['ply_sha']
    ref=js(H/f'identity/gsn-v34/{sc}.json')['raw']
    fit=js(Q/(sc+'.json')); hashes=fit['hashes'];items=fit['items']
    fixed=('xyz','adj','feature','codes','t','end','row','graph')
    assert all(hashes[k]==ref[k] for k in fixed) and sha((K/f'eval/{sc}.adj').read_bytes())==hashes['adj']
    assert hist['sourceIx']==pack['sourceIx']==hashes['codes'] and hashes['W']==pack['sourceW']
    assert hist['sourceW']==ref['W']
    fields=js(K/f'input/local/{tag}.json')
    assert fields==js(O/f'gsn-v9/models/general9/local/{tag}.json') and fields['feature']==m['feature_sha']
    gg=[g for g in grids if g['scene']==sc]
    assert len(gg)==30 and all(g['match']=='1' for g in gg)
    assert set(int(g['view'])for g in gg)==set(plan[sc]['train']) and not set(plan[sc]['train'])&set(plan[sc]['test'])
    prompts=0
    for v in plan[sc]['train']:
        with np.load(K/f'stim/sam2/{sc}/{v}.npz') as sig:
            r=train[sc,v]
            assert (str(sig['rgb']),str(sig['encoder']),len(sig['xy']),sha(sig['signal']))==(r['raw'],r['encoder'],int(r['n']),r['matched_sig'])
            prompts+=len(sig['xy'])
    row=dict(scene=sc,points=m['n'],frames=len(gg)//2,feature_maps=len(gg),prompts=prompts,field_exact=True,geometry_exact=True,ply_exact=True,addresses_exact=True,time_exact=True,readout_exact=True,graph_exact=True)
    for bank in ('contrast','assoc','link24','hsmall','hlarge','linked'):
        filename=f'{bank}/{tag}.aff'
        h=bank in ('link24','hsmall','hlarge')
        source=b if h else a
        root=K/('heat'if h else 'learn')
        assert (root/filename).with_suffix('.idx').read_bytes()==source.read(filename[:-3]+'idx')
        x=np.frombuffer(source.read(filename),'u1');y=np.fromfile(root/filename,'u1')
        row[bank+'_delta']=int((x!=y).sum())
    w0=gain(V/'ray',hist);w1=gain(K/'ray',pack)
    assert np.array_equal(w1,np.fromfile(K/f'eval/learn/srisk8/{tag}.aff','u1').reshape(2048,2048))
    dw=abs(w0.astype(int)-w1);ii,jj=np.nonzero(dw)
    diff.extend(dict(scene=sc,source=int(i),dest=int(j),original=int(w0[i,j]),trained=int(w1[i,j]))for i,j in zip(ii,jj))
    row.update(W_total=w0.size,W_changed=len(ii),W_max=int(dw.max()),packed_exact=hist['sha']==pack['sha'],clicks=len(items))
    for name in ('pickMatch','orderMatch','countMatch','wavesMatch','eventMatch'):
        row[name]=sum(t[name] for t in items)
        assert row[name]==len(items)
    vs=[v for v in views if v['scene']==sc]
    assert fit['same'] and all(v['equal']=='True' for v in vs)
    row.update(projections=len(vs),pixel_identical=sum(v['equal']=='True' for v in vs))
    for split,label in [('1','source'),('0','transfer')]:
        subset=[v for v in vs if v['source']==split]
        row[label+'_count']=len(subset)
        for metric in ('iou','ref_iou'):row[label+'_'+metric]=sum(float(v[metric])for v in subset)/len(subset)if subset else ''
    witness[sc]=dict(physical=m,old=ref,fresh=hashes,packed=pack['sha'],archived=hist['sha'],result=fit['sha'],projection=fields['projection'])
    print(sc,m['n'],row['W_changed'],row['W_max'],row['orderMatch'],len(vs))
    rows.append(row)
save(Q/'scenes.csv',rows)
if diff:save(Q/'weights_delta.csv',diff)
(Q/'hashes.json').write_text(json.dumps(witness,indent=2)+'\n')
total={k:sum(r[k]for r in rows)for k in ('points','frames','feature_maps','prompts','field_exact','geometry_exact','ply_exact','addresses_exact','time_exact','readout_exact','graph_exact','W_total','W_changed','packed_exact','clicks','orderMatch','eventMatch','projections','pixel_identical')}
total['W_max']=max(r['W_max']for r in rows)
total['W_exact_fraction']=1-total['W_changed']/total['W_total']
print(total)
(Q/'checks.json').write_text(json.dumps(total,indent=2)+'\n')
