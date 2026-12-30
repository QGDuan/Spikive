from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,tempfile,subprocess,csv,json
HERE=Path(__file__).resolve().parent
A=HERE.parents[2]/'gsn-v17'
RAM=Path(os.environ['LEARN18'])/'degree'
sys.path.insert(0,str(A/'code'))
import run17
run17.base16.LIVE=RAM.parents[1]/'ply'
def one(sc,t):
    tag=sc+'_'+t
    with tempfile.TemporaryDirectory(dir=RAM) as st:
        d=Path(st)
        ledger={};methods={}
        for name in ['B17','U17']:
            ref=json.loads((A/f'metrics/proof/{tag}_{name}.json').read_text())
            ledger[name]=ref['trace']['rec']
            methods[name]=ref['trace']['method']
        record=run17.build(sc,t,'U16',methods,d,None)
        record.update(ledger=ledger,methods=methods)
        (d/'meta.json').write_text(json.dumps(record))
        (d/'seen').symlink_to(RAM/(tag+'.seen'))
        subprocess.run(['node','--v8-pool-size=1',HERE/'events18.cjs',d],check=True)
        rows=json.loads((d/'trace.json').read_text())
        print(tag,len(rows),flush=True)
        return [dict(scene=sc,teacher=t,**r)for r in rows]
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:
        ans=list(p.map(lambda pair:one(*pair),[(s,t)for s in run17.SCENES for t in run17.FIELDS]))
    data=sum(ans,[])
    assert len(set((r['scene'],r['teacher'],r['tag'],r['q'])for r in data))==2400
    with (HERE/'events.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
