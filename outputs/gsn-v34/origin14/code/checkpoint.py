"""Exact historical continuation, explicitly separate from the independent fit.

Only V12's quantized per-view response summaries are restored. Their feature and
address identities must match the independent training run for every scene.
Never read archived linked, srisk, srisk8, time or end weights here.
"""
import os,sys,hashlib,shutil,json,zipfile,numpy as np
from pathlib import Path
K=Path(os.environ['K']);D=Path(sys.argv[1])
def sha(x):return hashlib.sha256(x).hexdigest()
def link(x): (K/x).symlink_to(D/x,target_is_directory=(D/x).is_dir())
if sys.argv[2]=='prepare':
    assert not (K/'ply').exists() and (D/'proof/checks.json').is_file()
    for x in ('input','stim'):link(x)
    for bank in ('heat/link24','heat/hsmall','heat/hlarge','learn/spatial','learn/native'):link(bank)
    (K/'ply').mkdir()
    records=[]
    restart=Path(__file__).resolve().parents[1]/'exact/restart12.zip'
    with zipfile.ZipFile(restart if restart.exists() else Path(os.environ['W12'])/'models/linked12.zip') as z:
        for scene in sorted((D/'ply').iterdir()):
            s=scene.name;tag=s+'_sam2'
            link('ply/'+s);link('eval/'+s+'.adj')
            for name in ['time12','end14']:
                shutil.copyfile(D/f'models/{name}/{tag}.json',K/f'models/{name}/{tag}.json')
            for bank in ('contrast','assoc'):
                base=f'{bank}/{tag}';ref=json.loads(z.read(base+'.json'))
                j=K/'learn'/(base+'.json');j.parent.mkdir(exist_ok=True)
                old=json.loads((D/'learn'/(base+'.json')).read_text())
                assert all(ref[k]==old[k]for k in ('idx','teacher','feature','scene','views'))
                ids=(D/'learn'/(base+'.idx')).read_bytes()
                assert sha(ids)==ref['idx']
                w=z.read(base+'.aff');assert sha(w)==ref['W']
                j.write_text(json.dumps(ref))
                j.with_suffix('.aff').write_bytes(w);j.with_suffix('.idx').write_bytes(ids)
                records.append(dict(scene=s,kind=bank,address=sha(ids),feature=ref['feature'],W=sha(w)))
    assert len(records)==16
    (K/'inputs.json').write_text(json.dumps(records,indent=2))
elif sys.argv[2]=='fit':
    assert sys.w14_isolated
    import banks14 as b
    b.torch.set_num_threads(1);b.torch.cuda.set_per_process_memory_fraction(.2)
    for s in b.f.plan:
        b.vote.calc(s,'sam2',['vote'])
        b.fit.fit_one(s,'sam2','linked')
else:raise ValueError('prepare / fit')
