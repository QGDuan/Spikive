"""Generate a separate equivalent runtime, leaving the preregistered decoder intact."""
from pathlib import Path
import subprocess,hashlib,json
R=Path(__file__).resolve().parent;J=R.parent
def source(p):
    k=str(p.relative_to(J.parent));d=p.read_bytes()
    assert hashlib.sha256(d).hexdigest()==json.loads((J/'metrics/lock.json').read_bytes())['sha256'][k]
    return d.decode()
f=source(J/'code/field21.cjs').replace("require('./base21.cjs')","require('../code/base21.cjs')")
left=f.index('    for(let g=1;g<K;g++)if(a[g])')
right=f.index('    const rank0=',left)
f=(f[:left]+'    flow21.sum(counts,p,rev,C);\n'+f[right:]).replace("'use strict';","'use strict';\nconst flow21=require('./flow.node');",1)
(R/'fastfield.cjs').write_text(f)
s=source(R/'once.cjs').replace("require('../code/field21.cjs')","require('./fastfield.cjs')")
assert s.count('  unit.net.finish();')==1
s=s.replace('  unit.net.finish();',"""  unit.net.finish();
  const afterCompile=performance.now();
  // Warm multiple activation sizes using only this branch's training stimuli.
  // Retain no memberships. Costs are charged to startup.
  for(const index of m.prime)unit.predict(index);
  const primeMs=performance.now()-afterCompile;""").replace('const meta={scene:','const meta={primeMs,scene:')
(R/'fast.cjs').write_text(s)
subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-fPIC','-fno-fast-math','-Wall','-Wextra',
                '-shared','-I/usr/include/node',R/'flow.cpp','-o',R/'flow.node'],check=True)

