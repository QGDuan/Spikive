"""Freeze one global family, address and W protocol before running the unseen clicks."""
from data16 import *
from datetime import datetime
import shutil
def lock():
    file=Z/'metrics/lock.json'
    assert not file.exists()
    choices={'Q16':'base','P16':'groupold','M16':'groupmean','U16':'groupspread','T16':'groupspread'}
    geom={k:('U15'if k=='T16'else'U16')for k in choices}
    receipts=[];files=[]
    assert len(read(Z/'metrics/independence480.csv'))==480
    for s in SCENES:
        for t in FIELDS:
            name=job(s,t)
            tag=Z/'archive'/name
            record=meta(tag)
            assert record['meta']['teacher']==t and record['meta']['scene']==s
            files.extend([tag.with_suffix('.json'),tag.with_suffix('.zst')])
            native=Z/'train/models'/name
            files.extend([native.with_suffix('.json'),native.with_suffix('.npz')])
            row=dict(scene=s,teacher=t,n=record['meta']['n'],native=meta(native)['weights']['W'])
            a0=np.fromfile(R/f'stage/{name}.c','<u2')
            prev=np.fromfile(R/f'stage/{name}.w','u1')
            cl=np.load(Z/f'learn/models/{name}.npz')['codes']
            row['moved']=int(np.sum(cl!=a0))
            for model in ('old','mean','spread'):
                path=R/'contacts'/model/name;dest=Z/'compact'/model/name
                dest.parent.mkdir(exist_ok=True,parents=True)
                m=meta(path)
                assert m['scene']==s and m['teacher']==t
                assert m['op']==('mean' if model=='old'else model)
                assert m['original_address']==(model=='old')
                assert m['src'][3]['W']==row['native']
                with np.load(path.with_suffix('.npz'))as raw:
                    c=raw['codes'];w=raw['gain']
                assert sha(c)==m['idx'] and sha(w)==m['W'] and np.array_equal(a0 if model=='old'else cl,c)
                assert not w[0].any() and not w[:,0].any()
                if model=='mean':mu=w
                if model=='spread':
                    row.update(corrected=int(np.sum(w!=mu)),changed_from_U14=int(np.sum(w.ravel()!=prev)),active_delta=float((w.astype(float)-mu).mean()),connections=int(np.sum(w>0)))
                row[model]=sha(w)
                for ext in ('.npz','.json'):
                    src=path.with_suffix(ext);target=dest.with_suffix(ext)
                    if not target.is_file():shutil.copyfile(src,target)
                    assert target.read_bytes()==src.read_bytes();files.append(target)
            receipts.append(row)
    dump(Z/'metrics/changes32.csv',receipts)
    files += [Z/'code'/name for name in ('data16.py','fit16.py','contacts16.py','field16.cjs','run16.py','origins16.cjs','archive16.py')]
    for name in ['render/train16.py','learn/fit.py','learn/assign.cc','train/refit16.py','train/raw16.sh','eval/query16.csv','eval/plan16.json','eval/fresh16_rays.csv','metrics/changes32.csv','metrics/independence480.csv','metrics/independence32.csv','metrics/development.csv']:
        files.append(Z/name)
    record={'when':datetime.now().astimezone().isoformat(timespec='seconds'),'primary':'U16','methods':choices,'geometry':geom,
        'basis':'V15 historical clicks only. One compact directed matrix. Prefer simultaneous gains in large recall and 2px boundary, main and cross-view IoU, no size oracle. Frozen V14 temporal gate.',
        'sha':{str(p.relative_to(Z)):sha(p.read_bytes())for p in files}}
    file.write_text(json.dumps(record,indent=1))
    print('LOCK',record['when'],record['primary'],len(receipts),len(files),sha(file.read_bytes()))
if __name__=='__main__':lock()
