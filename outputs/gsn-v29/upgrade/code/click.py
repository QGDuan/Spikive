"""Pixel matched, selected set held or decoded exactly once. No reference mask access."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os,sys,subprocess,csv,json,hashlib,tempfile
import numpy as np
U=Path(__file__).resolve().parents[1]; Z=U.parent; T=Z.parent
extra='--extra'in sys.argv;w14='--w14'in sys.argv
D=Z/'extended' if extra else Z
A='W14'if w14 else 'Adaptive'
P=(Z/('replay14' if extra else 'baseline') if w14 else D)/'predictions'
sys.path.insert(0,str(D/'code'))
if not w14:import predict as net
stage=os.getenv('GSN_CHECKPOINT','')
assert stage in (('','long','at5500')if extra else ('','long8'))
out=U/'matched'/stage;out.mkdir(exist_ok=True,parents=True)
rows=list(csv.DictReader((D/'judge/seeds.csv').open(encoding='utf-8-sig')))
def digest(x):return hashlib.sha256(x if isinstance(x,bytes)else np.ascontiguousarray(x)).hexdigest()
def click(s):
    name=s[2:]if extra else s
    new=U/(stage or ('fields'if extra else'core8'))/name
    old=(Path((_sp_data + '/gsn-v26/sam2'))if extra else T/'gsn-v14/ply')/name
    stem=s+'_sam2_'+A
    dest=out/(stem+'.json')
    if dest.exists()or not (new/'metrics.json').exists()or not(P/(stem+'.npz')).exists():return
    cfg=json.loads((new/'metrics.json').read_bytes());n=cfg['n']
    qs=sorted([{k:int(x[k])for k in ('src','x','y','seed','q')}for x in rows if x['scene']==s],key=lambda r:r['q'])
    assert [r['q'] for r in qs]==list(range(len(qs)))
    with tempfile.TemporaryDirectory(dir=U/'work')as td:
        tmp=Path(td);path=tmp/'clicks.json';path.write_text(json.dumps(qs))
        log=json.loads(subprocess.check_output(['node',U/'code/repick.cjs',old/'sam2',new/'sam2',s,path]))
        x=np.asarray([i[0]for i in log['refined']],'i4');y=np.asarray([q['seed']for q in qs],'i4')
        assert ((x<n)&(x>=-1)).all()
        with np.load(P/(stem+'.npz'))as locked:
            assert np.array_equal(y,locked['seeds'])
            original=locked['member_bits']
        seeds=sorted(set(x.tolist()+y.tolist())-{-1})
        if w14:
            (tmp/'seeds.json').write_text(json.dumps(seeds))
            args=[Z/'replay14/judge/d26.cjs',tmp,s,U/'w14/ray',T/'gsn-v18/ray/worker18.js']if extra else[Z/'baseline/code/w14.cjs',tmp,s]
            subprocess.run(['node',*args],check=True)
            ids={seed:np.fromfile(tmp/f'ids{i}','<i4') for i,seed in enumerate(seeds)}
        else:
            rec=net.load(s);field=net.Field(rec,'Adaptive')
            ids={seed:field.click(seed)['ids'].copy()for seed in seeds};field.close()
        def mask(seed):
            m=np.zeros(n,np.uint8)
            if seed>=0:
                assert ids[seed][0]==seed
                m[ids[seed]]=1
            return np.packbits(m)
        assert np.array_equal(original,np.stack([mask(i)for i in y]))
        picked=np.stack([mask(i)for i in x])
        np.savez_compressed(dest.with_suffix('.npz'),original=original,picked=picked,x=x,y=y)
        log.update(scene=s,n=n,method=A,cloud=cfg['cloud'],membership=digest(original),repicked=digest(picked),
            matches=int((x==y).sum()),missing=int((x<0).sum()),count=len(x))
        dest.write_text(json.dumps(log,ensure_ascii=False,indent=1)+'\n')
        print(stem,log['matches'],len(x),log['missing'],flush=True)
for s in sorted(set(x['scene']for x in rows)):click(s)
