"""Write separate experiment records tied to live weights and report membership overlap."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[2]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import json,hashlib,os
from pathlib import Path
import pandas as pd
import numpy as np
C=Path(__file__).resolve().parent
J=Path(os.environ.get('SPIKIVE_DATA',(_sp_data)))/C.name
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def store(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(d,indent=1,ensure_ascii=False)+'\n')
def table(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    d.to_csv(p,index=False,encoding='utf-8-sig',float_format='%.10g')
def main():
    release=C.parent/'gsn-v02-budget-release/release.json'
    reg=read(release)
    assert sha(release)==read(C/'http-8793.json')['manifest']==read(C/'regression.json')['manifest']
    keys=['scene','batch','i','seed']
    p=pd.read_csv(C/'clicks.csv',keep_default_na=False)
    grid=pd.read_csv(C/'input/overlap.csv')
    chk=[]
    for s,r in grid.groupby('scene'):
        path=J/f'tasks/{s}.npz'
        ref=read(C/f'refs/{s}.json')
        assert sha(path)==ref['file']
        with np.load(path) as z:
            rows=z['k']!=0
            for col in ('q','a','b'):
                r[col]=np.isin(r.seed,z[col][rows])
            r['pair_train_id']=r[['q','a','b']].any(axis=1)
        chk.append(r)
    g=pd.concat(chk,ignore_index=True)
    table(C/'checks/seed-overlap.csv',g)
    merged=p.merge(g,on=keys,validate='m:1')
    assert len(merged)==len(p) and len(g)==465
    sub=[]
    for part,t in [('all',merged),('outside_old_grid',merged[merged.grid==0]),('outside_train_pairs',merged[~merged.pair_train_id]),('outside_both',merged[~merged.pair_train_id & (merged.grid==0)])]:
        c=['basis','budget','mode']
        a=t.groupby(c+['scene'])[['iou','precision','recall']].mean().groupby(c).mean().reset_index()
        a['subset']=part;a['scenes']=t.scene.nunique();a['clicks']=len(t)//8
        sub.append(a)
    out=pd.concat(sub,ignore_index=True)
    table(C/'checks/overlap-scores.csv',out)
    print(out[(out.basis=='w14') & (out.budget=='matched')].pivot(index='mode',columns=['subset','clicks','scenes'],values='iou').round(3))
    tr=pd.read_csv(C/'training.csv',dtype={'budget':str},keep_default_na=False)
    tot=pd.read_csv(C/'summary.csv',dtype={'budget':str},keep_default_na=False)
    scenes=pd.read_csv(C/'scenes.csv',dtype={'budget':str},keep_default_na=False)
    for b in reg['rounds']:
        target=C/'results'/('W14-'+b)
        info=tr[tr.budget==b]
        assert len(info)==28*len(reg["decoders"]) and info.groupby('scene').steps.nunique().eq(1).all()
        meta={}
        for s in sorted(info.scene.unique()):
            ref=read(C/f'refs/{s}.json')
            val=ref['calls']['receiver']
            fits={}
            for m in reg['decoders']:
                path=C/f'fit/{b}/{s}/{m}.json'
                f=read(path)
                assert reg['training'][f'{s}/{b}/{m}']==sha(path)
                assert f['initial'][:5]==val['initial']
                assert f['steps']==val['accepted']
                assert f['rows']==ref['trainSha'] and f['end']==ref['calls']['sphere']['x']
                fits[m]=sha(path)
            meta[s]=dict(source=sha(C/f'refs/{s}.json'),rows=ref['trainSha'],models=fits)
        record=dict(version=target.name,default='v0.0',base='W14',release=sha(release),steps=b,
                    initialization='W14 initial',
                    terminal='W14 sphere',optimizer=info.solver.unique().tolist(),scenes=meta,files={})
        for k,z in [('training',info),('summary',tot[tot.budget==b]),('scenes',scenes[scenes.budget==b])]:
            file=target/(k+'.csv')
            table(file,z);record['files'][file.name]=sha(file)
        store(target/'record.json',record)
        print(target.name,len(meta),sha(target/'record.json'))
if __name__=='__main__':main()
