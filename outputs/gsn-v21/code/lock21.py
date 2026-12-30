"""One arm shared as an architecture, 32 independent parameter fits. Lock before new labels."""
from infer21 import *
import datetime
out=J/'metrics/lock.json'
def gather():
    return sorted([p for root in ['code','train','metrics/fits','models']for p in (J/root).rglob('*')if p.is_file() and 'logs' not in p.parts]+
           [J/'objects/lock.json',J/'objects/seed21.csv',J/'objects/query21.csv',HERE/'evidence.sha256',N/'evidence.sha256',
            HERE/'metrics/lock.json',J/'runtime/once.cjs',J/'runtime/start.py'])
def validate():
    cfg=meta(out)
    for k,v in cfg['sha256'].items():
        assert sha((J.parent/k).read_bytes())==v,k
    return cfg
def freeze(base,opt):
    assert not out.exists()and not (J/'eval/protocol.json').exists()
    assert not list((J/'metrics/proof').glob('*.json'))
    assert len(list((J/'train/checks').glob('*.json')))==32
    assert base in ('RadialHarmonic','RadialJoint','RadialGeometric')
    mode='_'+opt if opt else ''
    configs=dict(U19='U19',U20='U20',U21=base+mode,
            NoRadius21=base.removeprefix('Radial')+mode,NoFlow21=base+'ZDirect'+mode,
            TiedTime21=base+'ZTied'+mode,NoMoment21=base+'ZNoCam'+mode,
            Visited21=base+'_visited'+opt,NewOnly21=base+'_novel'+opt,
            Threshold21=base+('' if opt else '_bayes'))
    arms={k:method(v)for k,v in configs.items()}
    assert len(set(arms.values()))==len(arms) and all(arms[k]==CFG[k]for k in ('U19','U20'))
    check=[]
    for s in SCENES:
        for t in FIELDS:
            tag=job(s,t)
            spec=meta(J/f'models/{tag}')
            train=meta(J/f'train/checks/{tag}')
            assert train==meta(HERE/f'train/checks/{tag}')
            path=LIVE/s/(t+'.ply')
            hdr=meta(path)
            parent=np.load(path.with_suffix('.parent.npy'))
            f=np.memmap(path,'<f4',mode='r',offset=hdr['header'],shape=(hdr['n'],110))[:,61:93]
            mothers=f[:hdr['initial']]
            assert spec['teacher']==t and spec['scene']==s
            assert sha(mothers)==spec['feature'] and sha(f)==train['feature']==hdr['feature_sha']
            assert np.array_equal(mothers[parent],f) and sha(parent)==train['parent']
            for k,v in arms.items():
                if '+relay21+' in v:
                    fit=spec['fits'][v.split('+relay21+')[1].split('+')[0]]
                    assert np.isfinite(fit['params']).all()and fit['initial']>fit['final']
            for split in ['primary','legacy']:
                for k in ('U19','U20'):
                    row=meta(L/f'{split}/proof/{tag}_{k}')
                    orig=meta((HERE if split=='primary' else HERE/'large')/f'metrics/proof/{tag}_{k}')
                    assert row['ids_sha']==orig['ids_sha']
            check.append(dict(tag=tag,feature=spec['feature'],physical=train['feature'],support=spec['support_sha'],fit=sha(json.dumps(spec['fits'][base]).encode())))
    for k in ['feature','support','fit']:assert len({r[k] for r in check})==32
    cfg=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary='U21',methods=arms,
        calibration=base,decision=opt or 'train_expected_IoU',independent=check,
        policy='No rerank or retraining on U21. One unaltered frozen branch per stimulus. Eight scenes share architecture and learning rule. Old U20 clicks are development only.',
        endpoints='Mean same-view SAM2 IoU of displaced cameras, paired by 3D selected IDs. Report all, large, fresh-only. Inspect missed vs rejected, TP recovered, FP, gap and coverage.',
        sha256={str(p.relative_to(J.parent)):sha(p.read_bytes())for p in gather()})
    with out.open('x')as f:json.dump(cfg,f,indent=1)
    print(len(validate()['sha256']),sha(out.read_bytes()),configs)
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:print(validate()['utc'])
    else:freeze(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else '')

