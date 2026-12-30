"""Verify the original W14 archive, fresh runs, exact continuation and optionally the actual loopback service."""
from pathlib import Path
import csv,sys,json,hashlib,zipfile,numpy as np,urllib.request
R=Path(__file__).resolve().parents[1];H=R.parent;O=H.parent;V=O/'gsn-v14'
def load(p):return json.loads(p.read_bytes())
def digest(x):return hashlib.sha256(x).hexdigest()
def boot(raw):return json.loads(raw.decode('utf8').strip().split('=',1)[1].rstrip(';'))['packs']
def get(k):
    with urllib.request.urlopen('http://127.0.0.1:8793/'+k,timeout=15) as res:
        assert res.headers['X-GSN-Release']=='gsn-v34'
        return res.read()
def check():
    reference=boot((V/'ray/boot12.js').read_bytes());live='--live'in sys.argv
    if live:current=boot(get('boot12.js'))
    summary={'live':live,'scenes':{}}
    exact=load(R/'exact/ray/learned.json');assert len(exact)==8
    new=load(R/'models/learned.json')
    assert set(new)==set(exact)
    for k,x in exact.items():
        s=k.split('-')[0]
        assert x==reference[k] and x['teacher']=='sam2'
        raw=b''.join((R/'exact/ray/data10'/p).read_bytes() for p in x['parts'])
        assert digest(raw)==x['sha'] and raw==b''.join((V/'ray/data10'/p).read_bytes()for p in x['parts'])
        assert load(R/f'exact/models/scale14/{s}_sam2.json')==load(V/f'models/scale14/{s}_sam2.json')
        if live:
            assert x['sha']==current[k]['sha']
            assert raw==b''.join(get('data10/'+p)for p in current[k]['parts'])
        assert digest(b''.join((R/'models/data10'/p).read_bytes()for p in new[k]['parts']))==new[k]['sha']
        official=load(H/f'gold/{s}.json')
        for p in [R/'full',R/'proof',R/'chrome',R/'exact/proof']:
            data=load(p/(s+'.json'));assert data['same']and data['sha']==official['sha']==digest((p/(s+'.ids')).read_bytes())
            assert all(all(r[k]for k in ('pickMatch','orderMatch','eventMatch','countMatch','wavesMatch'))for r in data['items'])
        c=load(R/f'chrome/{s}.json')
        assert c['synapse']==new[k]['sha'] and c['trainedParts']==new[k]['parts']
        summary['scenes'][s]=dict(archive_and_exact=x['sha'],independent=new[k]['sha'],clicks=len(c['items']),ordered_id_sha=c['sha'])
    for p in [R/'full',R/'proof',R/'chrome',R/'exact/proof']:
        m=load(p/'summary.json')
        assert m['match_ids']==m['match_events']==m['clicks']==600 and m['images']==m['pixel_equal']==1130
    assert load(R/'exact/proof/checks.json')['W_changed']==0
    one,two=[load(q/'points.json') for q in (R/'challenge',R/'exact/challenge')]
    assert [[r[k]for k in ('scene','seed','group','q')]for r in one]==[[r[k]for k in ('scene','seed','group','q')]for r in two]
    for trial,t in [('independent',one),('exact',two)]:
        summary[trial]={}
        for label,n in [('legacy',71),('ray',512),('changed',190)]:
            group=[r for r in t if r['group']==label]
            assert len(group)==n
            if trial=='exact' or label!='changed':assert all(r['order']and r['events']for r in group)
            summary[trial][label]=dict(n=n,order=sum(r['order']for r in group),members=sum(r['iou']==1 for r in group),events=sum(r['events']for r in group),min_iou=min(r['iou']for r in group),mean_iou=np.mean([r['iou']for r in group]))
    for q in (R/'challenge',R/'exact/challenge'):
        sam=load(q/'sam2.json');assert sam['source']['exact']==71 and sam['transfers']['exact']==172 and all(r['original']==r['iou']for r in sam.values())
    for d in ('full','exact/proof'):
        f=load(R/d/'checks.json')
        assert all(f[k]==8 for k in ('field_exact','geometry_exact','ply_exact','addresses_exact','time_exact','readout_exact','graph_exact'))
    fixed=load(R/'exact/inputs.json')
    assert len(fixed)==16
    with zipfile.ZipFile(R/'exact/restart12.zip')as z,zipfile.ZipFile(O/'gsn-v12/models/linked12.zip')as all12:
        for item in fixed:
            t=item['kind']+'/'+item['scene']+'_sam2'
            assert digest(z.read(t+'.aff'))==item['W']
            for ext in ['.json','.aff']:assert z.read(t+ext)==all12.read(t+ext)
    paired=load(H/'studio/proof/live/w14-original8.json')
    assert paired['pass'] and len(paired['samples'])==8
    for r in paired['samples']:
        q=load(R/('exact/proof/'+r['scene']+'.json'))
        assert any(x['sha']==r['hash']and x['seed']==r['seed'] for x in q['items'])
        summary['scenes'][r['scene']]['url']=r['url']
    if '--record'in sys.argv:
        assert live
        (R/'acceptance.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('PASS | 8/8 original W14 files | 600 clicks | 1130 annotated views | 71 + 172 SAM2 views | 512 extra rays | 190 sensitive seeds | live:',live)
if __name__=='__main__':check()
