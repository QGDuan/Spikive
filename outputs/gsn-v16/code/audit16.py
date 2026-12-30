"""End-to-end independent checks on the immutable inputs and decisions."""
from data16 import *
import gzip
def shots(s,t,k):
    with gzip.open(Z/f'eval/blind/views/{s}_{t}_{k}.csv.gz','rt',encoding='utf-8-sig')as f:
        rows=[x for x in csv.DictReader(f)if x['source']=='True']
    return rows
def main():
    lock=meta(Z/'metrics/lock')
    for p,digest in lock['sha'].items():assert sha((Z/p).read_bytes())==digest,p
    audit=meta(Z/'eval/audit16')
    assert audit['checked_peak_id_counts']==audit['n_blind_projections']==18080
    assert audit['n_blind_decodes']==9600 and audit['checks']=='passed'
    hist=read(Z/'metrics/membership.csv')
    proof={};counts=[];example=[]
    for s in SCENES:
        for t in FIELDS:
            name=job(s,t);lik=[x for x in hist if (x['scene'],x['teacher'])==(s,t)]
            docs={}
            for k in lock['methods']:
                p=meta(Z/f'metrics/proof/{name}_{k}')
                desc=p['model'];trace=p['trace']['rec']
                assert (desc['scene'],desc['teacher'])==(s,t)
                source=shots(s,t,k)
                assert len(source)==len(trace)>0
                for i,x in enumerate(source):
                    r=trace[i]
                    assert int(x['seed'])==r['seed']and x['id_sha']==r['sha']and int(x['n'])==r['N']
                    if k in ('M16','U16'):
                        y=lik[i]
                        assert (x['x'],x['y'],x['idx'])==(y['x'],y['y'],y['idx'])
                        kind='new'if k=='U16'else'old'
                        assert int(x['web_fp'])==int(y[kind+'_fp'])
                        assert int(x['web_px'])-int(x['web_fp'])==int(y[kind+'_tp'])
                docs[k]=desc
                if k=='U16':
                    for f in (Z/'examples').glob(name+'_*.json'):
                        info=meta(f);sel=np.load(f.with_suffix('.ids.npy'))
                        r=next(x for x in source if (int(x['src']),int(x['x']),int(x['y']))==(info['view'],info['x'],info['y']))
                        assert r['id_sha']==info['sha']==sha(sel)and len(sel)==int(r['n'])
                        g=meta(Z/'archive'/name)['meta'];src=LIVE/f'{s}/{t}.ply'
                        h,x=ply(src)
                        hdr=re.sub(b'element vertex [0-9]+',b'element vertex '+str(len(sel)).encode(),h)
                        assert f.with_suffix('.ply').read_bytes()==hdr+x[sel].tobytes()
                        example.append(dict(scene=s,teacher=t,name=r['name'],camera=r['src'],x=r['x'],y=r['y'],ids=len(sel),iou=r['iou'],seed=int(sel[0]),sha=sha(sel),file=f.with_suffix('.ply').name))
            for h in ('feature','adj','weights','read14'):
                assert all(docs[k][h]==docs['U16'][h]for k in docs)
            assert docs['T16']['packs']['groupspread']==docs['U16']['packs']['groupspread']
            counts.append(len(lik));proof[name]=len(lik)
    assert sum(counts)==1200 and len(example)==6
    dump(Z/'examples/index.csv',example)
    shots_data=read(Z/'metrics/changes32.csv');arc=read(Z/'metrics/archives.csv')
    assert len(arc)==len(shots_data)==len(set(a['feature_sha']for a in arc))==32
    result=dict(models=len(proof),precommitted=len(lock['sha']),ordered_checks=5*sum(counts),trace_replays=sum(counts)*2,
        native_examples=len(example),moved=sum(int(i['moved'])for i in shots_data),corrected=sum(int(i['corrected'])for i in shots_data),
        n0=sum(int(i['n0'])for i in arc),n=sum(int(i['n'])for i in arc),raw_bytes=sum(int(i['bytes'])for i in arc),
        archive=sum(int(i['compressed'])for i in arc),training_observations=480,blind=audit['n_blind_decodes'],
        projections=audit['n_blind_projections'],sha_lock=sha((Z/'metrics/lock.json').read_bytes()),checks='passed')
    (Z/'metrics/verification.json').write_text(json.dumps(result,indent=1));print(result)
if __name__=='__main__':main()
