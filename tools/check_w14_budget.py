"""Check the single W14 deployment record and paired training without data or CUDA."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

folder=Path(__file__).resolve().parents[1]/'docs/results/w14-budget'
def load(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def read(p):
    return json.loads(p.read_bytes())
versions={'v0.0','v0.1','v0.2','v0.3'}
def check():
    reg=read(folder/'regression.json')
    assert reg['pass'] and reg['fits']==112 and reg['actualDecodes']==3720
    assert (reg['sameOrderedV00'],reg['identicalV00Masks'])==(465,1246)
    assert set(reg['versions'])==versions
    assert hashlib.sha256((folder/'summary.csv').read_bytes()).hexdigest()==reg['summary']
    assert reg['verifiedProjectionRows']==9968
    receipt=read(folder/'retained.json')
    assert receipt['pass'] and receipt['release']==reg['manifest']
    assert receipt['matched']==dict(identicalParameterPackets=112, multiPromptChecks=224, views=9968, decodes=3720)
    train_rows={}
    for budget in ('matched',):
        base=folder/('W14-'+budget)
        record=read(base/'record.json')
        assert record['release']==reg['manifest'] and record['steps']==budget
        assert len(record['scenes'])==28
        for k,v in record['files'].items():
            assert hashlib.sha256((base/k).read_bytes()).hexdigest()==v,(budget,k)
        fit,summary,scenes=[load(base/(k+'.csv')) for k in ('training','summary','scenes')]
        assert len(fit)==112 and len(scenes)==224
        for s,d in record['scenes'].items():
            rows=[r for r in fit if r['scene']==s]
            assert {r['mode'] for r in rows}==set(d['models'])==versions
            assert len(set(d['models'].values()))==len(versions)
            assert {r['data'] for r in rows}=={d['rows']}=={train_rows.setdefault(s,d['rows'])}
            assert len({(r['steps'],r['terminal'],r['init'],r['stream']) for r in rows})==1
            for r in rows:
                assert r['budget']==budget and r['clock_error']==r['terminal_error']=='0'
                frozen=r['mode']=='v0.0'
                assert (float(r['W_delta'])==0)==frozen
                assert 17<=int(r['steps'])<=26 and 15<=int(r['terminal'])<=18
                assert r['solver']=='L-BFGS-B'
        totals=[r for r in summary if r['subset']=='all']
        assert len(totals)==2*len(versions)
        for x in totals:
            d=[r for r in scenes if (r['mode'],r['basis'])==(x['mode'],x['basis'])]
            assert len({r['scene'] for r in d})==28 and len({r['physical'] for r in d})==19
            assert abs(statistics.mean(float(r['iou']) for r in d)-float(x['iou']))<1e-6
        print(record['version'],len(fit),'fits and',len(totals),'mean IoUs verified')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    check()
