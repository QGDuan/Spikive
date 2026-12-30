"""CPU-only checks for empirical measurements and archived selection IDs."""
from archive16 import *
import gzip
def main():
    locked=json.loads((Z/'metrics/lock.json').read_text())
    for p,b in locked['sha'].items():assert sha((Z/p).read_bytes())==b,p
    measured=read(Z/'metrics/ceiling-clicks.csv')
    frontier=read(Z/'metrics/membership.csv')
    cmd=0
    for s in SCENES:
        for t in FIELDS:
            name=job(s,t)
            m=meta(Z/'archive'/name)['meta']
            for arm in ('dc','joint'):
                record=meta(Z/arm/'models'/name)
                assert record['source']==m['ply_sha']
            actual={}
            for k in ('Q16','P16','M16','U16','T16'):
                p=meta(Z/f'metrics/proof/{name}_{k}')
                with gzip.open(Z/f'eval/blind/views/{name}_{k}.csv.gz','rt',encoding='utf-8-sig')as g:
                    rows=[r for r in csv.DictReader(g)if r['source']=='True']
                assert [q['id_sha']for q in rows]==[r['sha']for r in p['trace']['rec']]
                actual[k]=rows;cmd+=len(rows)
            my=[r for r in measured if r['scene']==s and r['teacher']==t]
            got=[r for r in frontier if r['scene']==s and r['teacher']==t]
            for hit,before,after,seen in zip(my,actual['M16'],actual['U16'],got,strict=True):
                for key in ['q','idx','click','src','x','y']:assert hit[key]==after[key],(name,key)
                assert abs(sum(float(hit[k])for k in 'same cross terminal seed'.split())-float(after['web_recall']))<1e-7
                assert abs(sum(float(hit[k])for k in 'silent_possible touched_stop touched_wait same cross terminal seed invalid silent_impossible uncovered'.split())-1.)<1e-7
                for prefix,r in [('old',before),('new',after)]:
                    assert int(r['web_px'])-int(r['web_fp'])==int(seen[prefix+'_tp'])
                    assert int(r['web_fp'])==int(seen[prefix+'_fp'])
    assert cmd==6000 and len(measured)==len(frontier)==1200
    for p in (Z/'examples').glob('*.json'):
        r=meta(p);sel=np.load(p.with_suffix('.ids.npy'))
        assert r['sha']==sha(sel)and sel[0]==r['seed']
    print(len(locked['sha']),'frozen inputs,',cmd,'ordered traces,',len(measured),'decision partitions and all exported examples OK.')
if __name__=='__main__':main()
