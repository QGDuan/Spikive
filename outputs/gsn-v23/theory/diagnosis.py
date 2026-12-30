"""Explain restrictions in the retained normal equations and in the runtime ledger."""
from pathlib import Path
import numpy as np,json,csv,hashlib
r=Path(__file__).resolve().parents[1]
def js(p):return json.loads(p.read_bytes())
def write(name,rows):
    with (r/'theory'/name).open('w')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    summary=[];eve=[]
    for m in sorted((r/'models').glob('*.json')):
        a=js(m);tag=m.stem;s,t=tag.split('_')
        z=js(r/f'metrics/signals/{tag}.json');q=js(r/f'recheck/models/{tag}.json')['scale']
        spec=a['fits']['Optical']
        with np.load(r/f'metrics/diagnostic/{tag}.npz')as data:
            g=data['Optical_gram'];coef=np.array(spec['params'])[0]
            rank=np.linalg.matrix_rank(g)
            v=np.zeros(40);v[[34,33,11]]=[1,-1,1]
            assert rank==39 and abs(v@g@v)/g[0,0]<1e-10
        summary.append(dict(scene=s,teacher=t,rows=z['nrows'],observed=z['observed'],mothers=z['mothers'],no_view=z['missing'],
            samples=z['samples'],bytes=z['bytes'],rank=rank,intercept=coef[0],design=spec['used'],loss0=spec['initial'][0],
            loss=spec['final'][0],condition=spec['condition'],residual=spec['residual'],slope=q['w'],shift=q['b'],scale_loss=q['loss']))
        for sub,k in [('', 'U23'),('confirm','U23V'),('recheck','U23S'),('peer','U23P')]:
            root=r/'metrics'/sub/'proof'
            p=js(root/f'{tag}_{k}.json');old=js(root/f'{tag}_U22.json')
            assert old['contacts_sha']==p['contacts_sha']
            for j,(o,u) in enumerate(zip(old['trace']['rec'],p['trace']['rec'],strict=True)):
                assert o['seed']==u['seed'] and o['touched']==u['touched']
                if 'pre23'in u:
                    assert u['N']==u['pre23']+u['relay23']-u['revoke23']-u.get('withdrawP',0)+u['aliases']
                    assert o['N']==u['pre23']+o['aliases']
                row=dict(scene=s,teacher=t,q=j,method=k,valid=int('pre23'in u),changed=int(o['sha']!=u['sha']))
                row.update({k:u.get(k,0) for k in ['N','touched','pre23','eligible23','unknown23','relay23','revoke23','abstain23','deltaTP23','deltaFP23','blockedAdd','blockedRemove','coreP','considerP','withdrawP']})
                eve.append(row)
    write('mechanism.csv',summary);write('events.csv',eve)
    print({k:sum(v[k]for v in summary)for k in ['mothers','no_view','samples','rows','observed','design','bytes']})
    for k in ['U23','U23V','U23S','U23P']:
        print(k,{h:sum(v[h]for v in eve if v['method']==k)for h in ['valid','changed','relay23','revoke23','abstain23','withdrawP']})
if __name__=='__main__':main()
