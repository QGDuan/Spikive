"""Score fixed 3-D membership on held-out photos. Read reference masks here only."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[2]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
from collections import defaultdict
import json,csv,hashlib,sys,time,os,gc
import numpy as np
here=Path(__file__).resolve().parent
D=here/sys.argv[1]
assert D.parent==here and D.is_dir()
T=here.parent/'spikive-v33'
old=here.parent/'spikive-01-direct'
os.environ.update(O=str((here.parent/'gsn-v14').resolve().parent),D=os.environ.get('SPIKIVE_DATA',(_sp_data)))
roots={'main':T/'judge','clock':T/'timejudge','confirm':T/'judge/confirm'}
os.chdir(roots['main'])
sys.path.insert(0,str(roots['main']))
from judge33a import optical,projection,measure,torch,score,sha,hd,read,rows,C
os.chdir(here)
torch.cuda.set_per_process_memory_fraction(4800*2**20/torch.cuda.get_device_properties(0).total_memory)
def csvfile(name,records):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)
@torch.inference_mode()
def run():
    start=time.monotonic()
    protocol=read(old/'diagnostic/trial/inputs.json')
    assert hd(score.__file__)==protocol['renderer'] and hd(roots['main']/'optics.py')==protocol['optics']
    for b,r in roots.items():
        assert hd(r/'receipt.json')==protocol[b] and hd(r/'cameras.json')==hd(roots['main']/'cameras.json')
    jobs=defaultdict(lambda:defaultdict(list))
    for r in rows(old/'judge/views.csv'):
        if r['arm']=='V0.0':jobs[r['scene']][int(r['view'])].append((r['batch'],int(r['i']),r))
    samples={(r['scene'],int(r['i']),int(r['target'])) for r in rows(old/'judge/examples.csv')}
    store=here.parent/'gsn-v02-budget-release/ray'
    sig=[hd(store/n) for n in ('worker29.js','multi29.js','budget14.js')]
    todo=[(s,b,t) for b in ('w14','clean') for t in ('matched',) for s in sorted(jobs)]
    (D/'scores').mkdir(exist_ok=True)
    seen=0;tables=[];images={};receipts={};decodes=[]
    while todo:
        found=False
        for s,basis,run in todo.copy():
            name=s+'.'+basis+'.'+run
            f=D/(name+'.json')
            if not f.exists():continue
            found=True;todo.remove((s,basis,run))
            z=read(f);assert z['sig']==sig and len(z['checks'])==4
            receipts[name]=hd(f);decodes+=z['result']
            csvpath=D/'scores'/(name+'.csv')
            if csvpath.is_file():
                proof=read(csvpath.with_suffix('.json'))
                assert proof['script']==hd(__file__) and proof['source']==hd(f) and proof['sha']==hd(csvpath)
                tables.extend(rows(csvpath));seen+=len(jobs[s])
                if csvpath.with_suffix('.npz').exists():
                    with np.load(csvpath.with_suffix('.npz')) as bank:images.update({k:bank[k] for k in bank.files})
                continue
            data={};lookup={};versions=sorted({r['version'] for r in z['result']})
            assert versions==['v0.0','v0.1','v0.2','v0.3']
            model,cols,ply=optical(s,'legacy')
            for r in z['result']:
                key=r['batch'],r['i'],r['version']
                assert key not in data and r['n']==len(cols) and r['scene']==s and r['basis']==basis and r['round']==run
                buf=np.fromfile(D/'bits'/(r['bitsha']+'.bin'),'u1')
                assert sha(buf)==r['bitsha'] and np.unpackbits(buf,count=r['n']).sum()==r['count']
                data[key]=buf;lookup[key]=r
            block=[];extra={}
            for v,entries in jobs[s].items():
                cam=C[s,v];w,h=cam['size'];assert not cam['trained']
                orders={(b,i,t):data[b,i,t] for b,i,r in entries for t in versions}
                preds=projection(model,cols,cam,orders);cov=preds.pop('coverage');seen+=1
                for b,i,r in entries:
                    assert ply==r['ply_sha'] and sha(cov)==r['visible']
                    with np.load(roots[b]/f'references/{s}_{v}.npz') as refs:ref=refs[r['x']+'_'+r['y']][int(r['k'])]
                    assert sha(ref)==r['ref']
                    for t in versions:
                        key=b,i,t;pr=preds[key];src=lookup[key]
                        assert src['seed']==int(r['seed'])
                        if basis=='w14' and run=='matched':
                            if t=='v0.0':assert sha(pr)==r['mask'],(s,i,v)
                            if b=='main' and (s,i,v) in samples:extra[sha(pr)]=pr.copy()
                        pixel=np.unpackbits(pr,count=w*h)[int(r['y'])*w+int(r['x'])]
                        block.append(dict(batch=b,scene=s,i=i,seed=src['seed'],view=v,source=r['source'],size=r['size'],name=r['name'],physical=r['physical'],mode=t,arm='full',basis=basis,budget=run,pixel=int(pixel),selected=src['count'],mask=sha(pr),**measure(pr,ref,cov,w*h)))
            del model,cols,preds,orders,data,lookup
            gc.collect();torch.cuda.empty_cache()
            if extra:
                np.savez_compressed(csvpath.with_suffix('.npz'),**extra);images.update(extra)
            csvfile('scores/'+name+'.csv',block)
            csvpath.with_suffix('.json').write_text(json.dumps(dict(sha=hd(csvpath),source=hd(f),script=hd(__file__))))
            tables+=block
            print(56-len(todo),name,len(tables),flush=True)
        if not found:
            if time.monotonic()-start>3600:raise TimeoutError(todo[:2])
            time.sleep(2)
    assert len(receipts)==56 and len(decodes)==465*8 and len(tables)==1246*8 and seen==260*2
    csvfile('views.csv',tables);csvfile('decodes.csv',decodes)
    np.savez_compressed(D/'examples.npz',**images)
    summary=dict(scenes=28,reference='SAM2.1',views=len(tables),score=hd(D/'views.csv'),decodes=hd(D/'decodes.csv'),source=hd(__file__),renderer=hd(score.__file__),receipts=receipts,signature=sig,matchedPixels=1246)
    (D/'checked.json').write_text(json.dumps(summary,indent=1)+'\n')
    print('Checked',len(tables))
if __name__=='__main__':run()
