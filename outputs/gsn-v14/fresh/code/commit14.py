"""Freeze V14 and its internal ablations before any V14 test.
Arguments come as quadruplets (14, V14, ray directory, expected digest),
(14A, description, ray directory, expected digest), etc.
"""
import sys,subprocess,re,json
from pathlib import Path
from fresh14_sample import OUT,ROOT,sha,lock
args=sys.argv[1:]
if len(args)%4 or len(args)<12:raise ValueError('expected at least full model and two variants')
names={'12':'V12','13':'V13'}
paths={};core={}
for k in range(0,len(args),4):
    rev,title,folder,expected=args[k:k+4]
    assert rev==['14','14A','14B','14C','14D','14E','14F'][k//4]
    p=Path(folder).resolve(strict=True)
    assert len(title)<130 and title and not any(x in title for x in ('|','\n'))
    digest=subprocess.check_output(['node',ROOT/'code/lock14.cjs',rev,p],text=True).strip()
    assert re.fullmatch('[a-f0-9]{64}',expected)and digest==expected,(rev,expected,digest)
    assert digest not in core.values()
    names[rev]=title;paths[rev]=str(p);core[rev]=digest
    print('frozen',rev,digest,title)
for rev,h in core.items():lock(ROOT/f'logs/V{rev}.lock',(h+'\n').encode())
lock(ROOT/'logs/variants.json',(json.dumps(names,ensure_ascii=False,indent=1)+'\n').encode())
lock(ROOT/'logs/paths.json',(json.dumps(paths,ensure_ascii=False,indent=1)+'\n').encode())
