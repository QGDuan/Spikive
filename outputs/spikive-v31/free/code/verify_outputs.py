"""Numerical provenance checks only, independent of any projected mask scores."""
from pathlib import Path
import hashlib,json
import numpy as np
import csv
U=Path(__file__).resolve().parents[1]
Q=U/'qa'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p).hexdigest()
def hd(p):return sha(p.read_bytes())
def table(name,rows):
    with (Q/name).open('w')as h:
        c=csv.DictWriter(h,rows[0].keys());c.writeheader();c.writerows(rows)
def check_arms():
    p=read(Q/'primary-freeze.json')
    assert all(hd(U/f)==v for f,v in p['sha256'].items())
    stamp=read(Q/'freeze.json')
    assert all(hd(U.parents[1]/f)==v for f,v in stamp['sha256'].items())
    assert stamp['default']==p['method']=='OnePass'
    paths=read(Q/'model-inputs.json')
    assert not [x for x in paths if x.endswith('.ply')or '/masked/'in x or '/judge/'in x]
    rows=[];snap=[]
    for x in sorted((U/'data').glob('*.json')):
        s=x.stem;main=read(x);ab=read(U/f'ablation/{s}.json')
        assert len(main['models'])==1 and ab['paired'] and ab['first_model_exact']
        assert ab['models']['OnePass']==main['models']['OnePass']
        assert ab['source']==main['source']
        for k,model in ab['models'].items():
            trace=ab['trace'][int(k=='Compress')]
            assert trace['mismatch']==0 and model['rows']==trace['rows']
            assert model['grad_error']<1e-6
            attr=dict(model);pars=attr.pop('parameters')
            if k=='OnePass':assert pars['G']>0
            if k=='NoGain':assert pars['G']==0
            if k=='NoScale':assert pars['context']==0
            rows.append(dict(scene=s,variant=k,**attr,**pars,proposal_count=trace['seedcount'],
                             first_arrivals=trace['first'],late_events=trace['history'],voltage_mismatch=trace['mismatch'],
                             train_device_peak=ab['MiB'],measured_seconds_four=ab['seconds']))
        for repeat,trace in enumerate(ab['trace']):
            for row in trace['seeds']:snap.append(dict(scene=s,stage=repeat,**row))
    assert len(rows)==28*5
    table('train.csv',rows);table('training_events.csv',snap)
    return set(stamp['arms'])
def audit():
    variants=check_arms();summary=[];time=[];pred=[]
    groups={'predictions':'seeds.json','extra':'extra/seeds.json','reserve':'reserve/seeds.json',
            'new':'new-seeds.json','new-extra':'extra-new-seeds.json','new-reserve':'reserve-new-seeds.json',
            'peak':'peak-seeds.json','peak-extra':'extra-peak-seeds.json','peak-reserve':'reserve-peak-seeds.json'}
    for g,seedpath in groups.items():
        if not (Q/f'{g}.json').exists():continue
        info=read(Q/f'{g}.json')
        p=U.parent/'judge'/seedpath
        orders=read(p)
        assert hd(p)==info['seedsha'] and info['freeze']==hd(Q/'freeze.json')
        assert set(info['sha256'])=={s for s,v in orders.items()if v}
        rows=[]
        for s,v in info['sha256'].items():
            path=U/g/f'{s}.npz'
            assert hd(path)==v
            signature=read(U/f'data/{s}.json')['source']
            meta=read(U/f'metrics/{g}/{s}.json')
            assert meta['xyz']==signature['xyz'] and meta['token']==signature['token'] and meta['freeze']==info['freeze']
            assert meta['seeds']==info['seedsha']
            n=meta['n']
            d={(r['method'],r['q']):r for r in meta['events']}
            assert len(d)==len(orders[s])*len(variants)
            with np.load(path)as z:
                assert set(z.files)==variants
                for k in z.files:
                    buf=z[k]
                    assert buf.dtype==np.uint8 and buf.shape==(len(orders[s]),(n+7)//8)
                    assert sha(buf)==meta['arrays'][k]
                    for q,i in enumerate(orders[s]):
                        r=d[k,q]
                        a=np.unpackbits(buf[q],bitorder='big')
                        assert r['seed']==i and a[i]and not a[n:].any() and int(a.sum())==r['fired']
                        assert sha(buf[q])==r['packed']
                        rows.append(dict(scene=s,group=g,**r))
                if g=='new':
                    with np.load(U/f'touch/{s}.npz')as contact:
                        assert set(contact.files)=={'seen','blocked'}
                        a=contact['seen'];b=contact['blocked'];f=z['V31']
                        assert a.shape==b.shape==f.shape
                        assert not np.any((f|b)&~a)and not np.any(b&f)
                        for q,i in enumerate(orders[s]):
                            assert int(np.unpackbits(a[q]).sum())==d['V31',q]['seen']
                            assert int(np.unpackbits(b[q]).sum())==d['V31',q]['blocked']
        for k in sorted(variants):
            items=[x for x in rows if x['method']==k];assert len(items)==info['count']
            fires=sum(x['fired']-1 for x in items)
            cross=sum(x['cross']for x in items)
            summary.append(dict(group=g,method=k,points=len(items),scenes=len(info['sha256']),active=fires,
                                covered=sum(x['observed']for x in items),not_started=sum(x['first']==0 for x in items),
                                history=cross,fraction=cross/max(1,fires),with_history=sum(x['cross']>0 for x in items),
                                seen=sum(x['seen']for x in items),blocked=sum(x['blocked']for x in items),
                                no_common=sum(x['fired']-x['overlap_views']for x in items),
                                median_ms=np.median([x['query_ms']for x in items]),p95_ms=np.percentile([x['query_ms']for x in items],95)))
        pred.extend(rows)
        print(g,len(rows),len(orders),flush=True)
    table('events.csv',summary);table('events_by_click.csv',pred)
    return len(summary)
if __name__=='__main__':audit()
