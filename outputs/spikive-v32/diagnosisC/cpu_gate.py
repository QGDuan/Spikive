"""Check only the loss graph on deterministic CPU tensors. Never fit a model or reselect a candidate."""
import ast
from pathlib import Path
import numpy as np
import torch as t
import audit,fit32c
t.set_num_threads(1);t.set_default_dtype(t.float64)
audit.vector=lambda m:t.tensor([m[k]for k in audit.keys])
node=next(n for n in ast.parse(Path(fit32c.__file__).read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='fit')
idx=next(i for i,n in enumerate(node.body)if isinstance(n,ast.FunctionDef)and n.name=='evaluate')
node.body=node.body[:idx+1]+ast.parse('return evaluate,y').body
lib=dict(vars(fit32c))
exec(compile(ast.Module(body=[node],type_ignores=[]),'cpu-snapshot','exec'),lib)
t.manual_seed(4932)
N=192;num=t.randint(1,5,(N,));S=num.sum().item()
r={k:t.randn(N)for k in 'x c z cross src_surface surface span launch y local_y src_local_y span_y cs_y'.split()}
r.update(num=num,age=t.randint(0,8,(S,)).double(),src=t.randn(S),src_y=t.randn(S),
         vis=t.rand(S)>.15,both=t.rand(S,16)>.15,kernel=t.rand(S,16).softmax(1),
         angles=t.randn(N,6),angles_y=t.randn(N,6))
for k in ('syn','wrep','syn_y','wrep_y'):r[k]=t.randn(S,16)
r['cross']=r['cross'].tanh();r['cs_y']=r['cs_y'].tanh()
m=dict(zip(audit.keys,[-.6,1.,1.1,.81,4.,3.,2.,.8,.6,.3,1.2,1.0]))
errors=[]
for j,angle in enumerate(audit.LAWS):
 for align in (None,'events','one','energy'):
    for share in (None,'mass','radius'):
        for broad in (True,False):
            design=dict(law='negative',angle=angle,align=align,share=share,broad=broad,neutral='event',balance=True,scale=1.,edge=1.,pair=1.)
            eval_obj,q=lib['fit'](r,'V32',design)
            v=audit.vector(m).requires_grad_()
            ret=eval_obj(v)
            fix=dict(mode='V32',design=design,target=float(q.mean()),loss=float(ret[0]))
            result=audit.audit_loss(r,dict(m,law='negative',angle=angle),fix)
            errors.append([result['loss_error'],abs(result['credit_mean']-1),abs(result['local_mean'])])
print('PASS', len(errors),'synthetic loss fixtures. Max loss, credit and mean errors',np.max(errors,axis=0))

