"""Summarize descriptive statistics of held, old V30 only. No deployment or training input."""
import pandas as pd
import numpy as np
from pathlib import Path
U=Path(__file__).resolve().parents[1]
r=pd.read_json(U/'work/descriptors.json')
d=pd.read_csv(U.parents[1]/'spikive-v30/judge/eval/observed/views.csv')
x=d[d.source==0].groupby(['scene','seed','size'])[['source_fraction','iou','precision','recall']].mean().reset_index()
x=x.merge(r,on=['scene','seed'])
x['gap']=x.precision-x.recall
s=x.drop(columns=['scene','seed'])
y=s.groupby('size').mean().T
print(y.join(s.drop(columns=['size']).corr('spearman')[['source_fraction','gap']].rename(columns={'source_fraction':'rank_area','gap':'rank_gap'})).round(3).to_string())
