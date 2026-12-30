"""Validate the independent chain rule against fit32b.evaluate on synthetic CPU tensors.
No code minimization and no real events. Read only the objective prefix of fit()."""
import ast
from pathlib import Path
import numpy as np
import torch as t
import audit,fit32b
t.set_num_threads(1)
t.set_default_dtype(t.float64)
audit.vector=lambda m:t.tensor([m[k]for k in audit.keys])
node=next(n for n in ast.parse(Path(fit32b.__file__).read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='fit')
idx=next(i for i,n in enumerate(node.body)if isinstance(n,ast.FunctionDef)and n.name=='evaluate')
node.body=node.body[:idx+1]+ast.parse('return evaluate,y').body
lib=dict(vars(fit32b))
exec(compile(ast.Module(body=[node],type_ignores=[]),'cpu-snapshot','exec'),lib)
t.manual_seed(4930)
N=100;num=t.randint(1,5,(N,));S=num.sum().item()
r={k:t.randn(N)for k in 'x c z cross src_surface surface span launch y local_y src_local_y span_y cs_y'.split()}
r.update(num=num,age=t.randint(0,8,(S,)).double(),src=t.randn(S),src_y=t.randn(S),
         vis=t.rand(S)>.15,both=t.rand(S,16)>.15,kernel=t.rand(S,16).softmax(1))
for k in ('syn','wrep','syn_y','wrep_y'):r[k]=t.randn(S,16)
r['cross']=r['cross'].tanh()
r['cs_y']=r['cs_y'].tanh()
m=dict(zip(audit.keys,[-.6,1.,1.1,.81,4.,3.,2.,.8,.6,.3,1.2,1.0]))
for name,(mode,design)in audit.read(audit.T/'retrain/config.json').items():
    eval_obj,q=lib['fit'](r,mode,design)
    v=audit.vector(m).requires_grad_()
    ret=eval_obj(v)
    u=fit32b.forward(v,audit.activated(r,dict(m,law=design['law'])))[0]
    fix=dict(mode=mode,design=design,dW=float(ret[8]),dB=float(ret[9]),dD=float(ret[11]),target=float(q.mean()),loss=float(ret[0]),
      bias=float((u.sigmoid()-q).mean().detach()),active=float((u>=0.).double().mean()))
    errors=audit.inspect_fit(r,dict(m,law=design['law']),fix)
    print(name,errors['loss_error'],errors['grad_err'])

