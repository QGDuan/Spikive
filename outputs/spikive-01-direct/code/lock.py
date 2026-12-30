from base import *
from collections import Counter

counts=Counter()
for s in scenes:
    rec=read(C/f'runtime/{s}.json')
    assert rec['worker']==sha((S/'worker29.js').read_bytes())
    for batch in ('main','confirm','clock'):
        arm='V0.1-M'
        rows=[r for r in rec['rows'] if r['batch']==batch and r['arm']==arm]
        x=np.fromfile(J/f'responses/{s}/{batch}.bin','u1').reshape(len(rows),-1)
        for j,r in enumerate(rows):
            assert j==r['i'] and sha(x[j])==r['member'] and int(np.unpackbits(x[j]).sum())==r['selected']
        out=C/f'predictions/{batch}'
        out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/f'{s}.npz',**{arm:x})
        counts[batch]+=len(x)
assert sum(counts.values())==465
print(counts)
for kind,paths in [('decoders', [*C.glob('code/*'),*C.glob('net/*.json'),*C.glob('fit/*.json'),*C.glob('runtime/*.json'),
                               S/'worker29.js',S/'joint01.js',*S.glob('joint01/*.bin'),*J.glob('model/*.npz')]),
                   ('predictions',list(C.glob('predictions/*/*.npz')))]:
    file=C/f'qa/{kind}.sha256'
    content=''.join(sha(p.read_bytes())+'  '+os.path.relpath(p,C)+'\n' for p in sorted(paths) if p.is_file())
    if file.exists(): assert file.read_text()==content
    else: file.write_text(content)
