"""Compact summaries of fixed-training-protocol interventions, without masks or classification."""
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parent
a=pd.read_csv(D/'audit.csv');t=pd.read_csv(D/'arms.csv')
g=pd.read_csv(D/'totals.csv').set_index(['drop','group'])
print(t.groupby('arm')[['signed_target','centered','delta_target','target','b','surface','crossW','crossB','gD_zero','gB_zero']].mean().round(7).to_string())
print('Maximum loss and gradient errors over all fits')
print(t[['loss_error','target_error','balance_error','grad_err']].max().to_dict())
print('Surface and cross-B gradients at coefficient=0')
print(a[['gD_zero','gB_zero','dD','dB','surface','used_mib']].agg(['mean','min','max']).round(8).to_string())
print(g.xs('all',level='group')[['inhibited','assisted','robust_inhibited','robust_assisted','inhibition_scenes','assistance_scenes']].to_string())
print(g.loc[['surface','crossW+crossB']][['rows','lower','higher','inhibited','assisted']].to_string())
print('Scene-local totals from training seeds')
r=pd.read_csv(D/'events.csv')
print(r[(r.scene.isin(['d_Horse','d_kitchen']))&(r.group=='all')&r['drop'].isin(['surface','crossW+crossB','crossB'])][['scene','drop','rows','inhibited','assisted']].to_string(index=False))
b=t.pivot(index='scene',columns='arm',values='b')
print('Intercept recoils',int((b.V32B>b.V32B_Unbalanced).sum()),'of 28')

