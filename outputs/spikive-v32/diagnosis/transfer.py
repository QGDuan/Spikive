"""Decompose dL/d(lambda) into target substitution, intercept compensation, and remaining parameter changes."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.special import expit
T=Path(__file__).resolve().parent
V=T.parents[1]/'spikive-v31'
def params(role,s,name):
    return json.loads((V/f'{role}/models/{s}.json').read_bytes())['models'][name]['parameters']
out=[]
for path in sorted((T/'work/events').glob('*.npz')):
    with np.load(path)as z:
        s=path.stem
        db=params('receiver',s,'Receiver')['b']-params('calibration',s,'Conditional')['b']
        g=lambda delta:(delta*z['h']).mean()
        p=expit(z['u']);p0=expit(z['u0']);pb=expit(z['u0']+db)
        q=z['q'];q0=z['q0']
        row=dict(scene=s,baseline=g(q0-p0),delta_q=g(q-q0),target_only=g(q-p0),
          db=db,delta_intercept=g(p0-pb),after_b=g(q-pb),remaining=g(pb-p),receiver=g(q-p),
          shift_q=(q-q0).mean(),shift_p=(p-p0).mean())
        assert abs(row['baseline']+row['delta_q']+row['delta_intercept']+row['remaining']-row['receiver'])<1.e-12
        out.append(row)
a=pd.DataFrame(out).set_index('scene')
assert len(a)==28 and np.allclose(a.receiver,pd.read_csv(T/'loss-profile.csv').set_index('scene').loc[a.index,'grad'])
print(a.agg(['mean','min','max']).round(8).to_string())
print((a<0).sum().to_dict())
a.to_csv(T/'transfer.csv')

