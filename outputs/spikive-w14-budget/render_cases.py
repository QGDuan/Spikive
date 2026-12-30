"""Recover projection bitmaps for exactly the six registered cases in every budget."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[2]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os, sys, numpy as np, json, gc, csv
from collections import defaultdict
root=Path(__file__).resolve().parent
p=root/'play'
O=root.parent
T=O/'spikive-v33/judge'
os.environ['TORCH_EXTENSIONS_DIR']=os.environ['TMPDIR']+'/extensions'
os.environ.update(O=str((O/'gsn-v14').resolve().parent),D=os.environ.get('SPIKIVE_DATA',(_sp_data)))
sys.path.insert(0,str(T))
os.chdir(T)
from judge33a import optical,projection,torch,score,sha,hd,read,C
os.chdir(root)
def table(path):
    with path.open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))
@torch.inference_mode()
def check():
    torch.cuda.set_per_process_memory_fraction(4800*2**20/torch.cuda.get_device_properties(0).total_memory)
    old=read(p/'checked.json')
    assert hd(score.__file__)==old['renderer'] and hd(p/'views.csv')==old['score']
    index=defaultdict(list)
    for case in table(O/'spikive-01-direct/judge/examples.csv'):
        index[case['scene'],int(case['i'])].append(int(case['target']))
    ids={k:min(v) for k,v in index.items()}
    assert len(ids)==6
    records=defaultdict(list)
    for row in table(p/'views.csv'):
        s,i,v=row['scene'],int(row['i']),int(row['view'])
        if row['batch']=='main' and row['basis']=='w14' and ids.get((s,i))==v:
            records[s,v,row['budget']].append(row)
    assert sum(map(len,records.values()))==24
    cache={};count=0
    for s in sorted(set(s for s,v,r in records)):
        model,colors,ply=optical(s,'legacy')
        for (scene,v,budget),result in sorted(records.items()):
            if scene!=s:continue
            name=s+'.w14.'+budget
            rec=p/(name+'.json');assert hd(rec)==old['receipts'][name]
            inputs={(r['i'],r['version']):r for r in read(rec)['result'] if r['batch']=='main'}
            orders={}
            for row in result:
                key=int(row['i']),row['mode']
                a=inputs[key]
                buf=np.fromfile(p/'bits'/(a['bitsha']+'.bin'),'u1')
                assert sha(buf)==a['bitsha'] and a['seed']==int(row['seed'])
                assert a['n']==len(colors) and a['count']==np.unpackbits(buf,count=a['n']).sum()
                orders[key]=buf
            pred=projection(model,colors,C[s,v],orders)
            for row in result:
                m=pred[int(row['i']),row['mode']]
                assert sha(m)==row['mask']
                cache[row['mask']]=m
                count+=1
        del model,colors,pred
        gc.collect();torch.cuda.empty_cache()
        print(s,count,'projections',flush=True)
    assert count==24
    np.savez_compressed(p/'registered.npz',**cache)
    (root/'checks/cases.json').write_text(json.dumps(dict(images=count,unique=len(cache),source=old['score'],file=hd(p/'registered.npz'),device=torch.cuda.get_device_name()),indent=2)+'\n')
if __name__=='__main__':check()
