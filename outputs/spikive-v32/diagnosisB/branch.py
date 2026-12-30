"""Independent, scalar definitions for checking each branch in dendrite.contrast."""
from pathlib import Path
import torch as t
import ast,itertools
source=Path(__file__).resolve().parents[1]/'code/dendrite.py'
def branch(local,seed,agreement,law):
    # cap() uses explicit piecewise selection, independent from training clamp operations.
    def neg(x):return t.where(x<0,x,0.)
    if law=='linear':return local
    if law=='negative':return neg(local)
    if law=='relative':return neg(local-seed)
    if law=='lower':return neg(local-neg(seed))
    if law=='paired':return neg(local)*(-neg(agreement))
    if law=='conditional':return neg(local)*(1+neg(-agreement))
    if law=='discord':return neg(local)*(1-agreement)/2
    if law=='adaptive':return neg(local-neg(seed))*(1-agreement)/2
    raise ValueError(law)
def probe_cpu():
    code=ast.parse(source.read_text())
    func=next(z for z in code.body if isinstance(z,ast.FunctionDef)and z.name=='contrast')
    lib={'t':t}
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(source),'exec'),lib)
    z=t.tensor(list(itertools.product([-1.,-.6,0.,.2,.6,1.],repeat=3)),dtype=t.float64)
    loc,seed,agg=z.T
    for rule in ('linear','negative','relative','lower','paired','conditional','discord','adaptive'):
        s=lib['contrast'](loc,seed,agg,rule)
        assert t.equal(s,branch(loc,seed,agg,rule))
        if rule!='linear':assert bool((s<=0.).all())
        if rule=='paired':assert bool((s[agg>=0]==0).all())
        if rule=='conditional':assert bool((s[agg==1]==0).all())
        for sd in [0.03,.15,.83]:
            assert t.allclose(s/sd,branch(loc/sd,seed/sd,agg,rule),rtol=1.e-12,atol=1.e-12)
    print('PASS | 8 response branches, 216 sign and magnitude combinations each, 3 scales')
if __name__=='__main__':probe_cpu()
