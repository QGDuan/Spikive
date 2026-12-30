"""Join both projection manifests to the archived decoder hashes and fixed camera list."""
import csv,hashlib,json,sys
from pathlib import Path
base=Path(__file__).resolve().parent
e=base.parents[1]/'eval'
def load(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(cache):
    if cache:import numpy as np
    query=load(e/'query19.csv')
    lock=json.loads((e/'lock19.json').read_bytes())
    assert digest(e/'query19.csv')==json.loads((e/'plan19.json').read_bytes())['queries_sha']
    assert digest(e/'plan19.json')==lock['plan']
    totals=[]
    for alt,folder,stem in [(False,'gsref','projection'),(True,'gsalt','alternate')]:
        files=load(base/(stem+'0.csv'))+load(base/(stem+'1.csv'))
        assert len(files)==608
        seen={};count=0;paired=0
        for r in files:
            s,t,m,g=[r[k]for k in ('scene','teacher','method','geometry')]
            name='_'.join((s,t,m)); assert lock['geometry'][m]==g and name not in seen
            pred=json.loads((e/'blind/views'/(name+'.csv.json')).read_bytes())['pred']
            cameras=load(e/'proof'/(s+'_'+t+'_'+g+'_alpha.csv'))
            alpha={v['view']:v for v in cameras}
            assert r['decoder_sha']==pred and all(v['ply_sha']==r['ply_sha']for v in cameras)
            seen[name]=(pred,r['ply_sha'])
            keys={q['q']+'_'+v:v for q in query if q['scene']==s for v in q['views'].split('|')if (v!=q['src'])==alt}
            assert len(keys)==int(r['queries'])==int(r['checked_area'])
            assert int(r['checked_paired_bytes'])==(len(keys) if m in ('U18','U19') else 0)
            count+=len(keys);paired+=int(r['checked_paired_bytes'])
            if cache:
                path=Path('/dev/shm/gsn19')/folder/(name+'.npz')
                assert digest(path)==r['sha']
                with np.load(path,allow_pickle=False)as z:
                    assert set(z.files)==set(keys)
                    for k,v in keys.items():
                        x=z[k];w=int(alpha[v]['w']);h=int(alpha[v]['h'])
                        assert x.ndim==1 and x.dtype==np.uint8 and x.size==(w*h+7)//8
        totals.append(seen)
        assert count==(20140 if alt else 22800) and paired==(2120 if alt else 2400)
        print(folder,len(seen),'fields',count,'masks',paired,'original paired byte checks')
    assert totals[0]==totals[1]
    print('608/608 matching decoder and PLY hashes across cameras. RAM checked =', cache)
if __name__=='__main__':check('--ram' in sys.argv)
