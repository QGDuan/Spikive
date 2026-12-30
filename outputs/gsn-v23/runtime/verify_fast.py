"""Same field, same rays. Only moments and ranking are fused for U23 and U23S."""
from verify_live import *
from pathlib import Path
sys.path.insert(0,str(J/'recheck/code'))
from lockS import validate as validateS
def run(s,t,scale,arm='U23S'):
    label=arm if scale else 'U23';tag=job(s,t)
    dest=RUNTIME/'timing'/f'U16_{tag}_{label}_fast.json'
    if dest.exists():return
    if not scale:
        bench(s,t,label,backend='fast');return
    case='peer'if arm=='U23P'else 'recheck'
    values=[dict(view=int(r['src']),x=int(r['x']),y=int(r['y']))for r in read(J/f'objects/{case}/query22.csv') if r['scene']==s]
    proof=meta(J/f'metrics/{case}/proof/{tag}_{label}')
    records=[]
    with Session(s,t,'U16',label,'fast')as service:
        start=service.info['startupMs']
        for point,check in zip(values,proof['trace']['rec'],strict=True):
            row=service.query(**point)
            assert (row['hit'],row['uid'],row['n'],row['idsHash'])==(check['seed'],check['seed'],check['N'],check['sha'])
            assert service.info['modelS']==proof['model']['modelS'] and service.info['model23']==proof['model']['model23']
            for k,v in row['events'].items():assert check[k]==v,(tag,k,v,check[k])
            records.append(dict(**point,**row))
    with dest.open('x')as f:json.dump(dict(scene=s,teacher=t,name=label,method=proof['trace']['method'],backend='fast',state='U16',startup=start,rows=records),f)
    print(tag,label,len(values),flush=True)
if __name__=='__main__':
    validateS()
    for i,s in enumerate(SCENES):
        for j,t in enumerate(FIELDS):
            if '--peer'in sys.argv:run(s,t,True,'U23P')
            else:
                for k in range(2):run(s,t,(i+j+k)%2)
    report()

