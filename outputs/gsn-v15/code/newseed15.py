"""Intervene on picking only, on a fixed old network. Render the transported decision on D15."""
from carry15 import *
import subprocess,tempfile
def reseed(sc,t,base,seeds,parent,repick):
    old=json.loads((TMP/f'in/{sc}_{t}_U14.json').read_text())
    for j,(r,p) in enumerate(zip(old['rows'],repick)):
        assert all(r[k]==p[k]for k in ('src','x','y')) and r['seed']==seeds[j]
        r['seed']=int(parent[p['seed']]) if p['seed']>=0 else -1
    with tempfile.TemporaryDirectory()as tmp:
        d=Path(tmp);imp=d/'seed.json';imp.write_text(json.dumps(old))
        subprocess.run(['node',BASE/'code/newseed15.cjs',sc,t,'U14',d,imp],check=True)
        rec=json.loads((d/'U14.json').read_text())['rec'];seq=np.fromfile(d/'U14.bin','<i4')
        assert len(rec)==len(seeds)
        ids=[];start=0
        for j,r in enumerate(rec):
            assert r['seed']==old['rows'][j]['seed']
            item=seq[start:start+r['N']]; start+=r['N']
            assert sha(item)==r['sha']
            if r['seed']==seeds[j]:assert np.array_equal(item,base[j])
            ids.append(item)
        assert start==len(seq)
        return ids
if __name__=='__main__':
    pending=[(sc,t)for sc in ('scan97','scan24','room','bonsai','lounge','horse','garden','truck') for t in s.TEACHERS if not file(sc,t,'ancestor').exists()]
    driver=s.setup_device()
    torch.cuda.set_per_process_memory_fraction(1450*2**20/torch.cuda.get_device_properties(0).total_memory)
    with ThreadPoolExecutor(2)as workers:
        while pending:
            for sc,t in pending.copy():
                if not file(sc,t,'U15').exists():continue
                transport(sc,t,'U15',workers,reseed);pending.remove((sc,t));gc.collect();torch.cuda.empty_cache()
            if pending:time.sleep(4)
