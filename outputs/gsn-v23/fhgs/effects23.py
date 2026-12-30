"""Descriptive separation of fixed color, structural and final render changes using sealed rows only."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd
from tables23 import J,T,publish
K=J.parents[1]/'gsn-v22/fhgs'
def js(p):return json.loads(p.read_text())
def long_scene(s):
    tag=s+'_sam1'
    root=K/'horse' if s=='horse'else K
    src=root/'measure/decomposition'
    stamp=js(src/'support.json')
    archive=js(root/'models/Bound30'/(tag+'.json'))['export']
    assert stamp['field']==archive['ply_sha']
    saved=js(J/'measure/Frozen30'/(tag+'.json'))
    assert saved['prior']==archive['ply_sha']
    geo=js(J/'geometry/Frozen30'/(tag+'.json'))
    # Same discrete parent/axis pairs do not establish identical raster tie ordering.
    assert geo['same_uid']==stamp['pairs']==geo['splits'] and geo['axis0']==stamp['axis0']
    assert geo['ordered_pairs']==geo['prior_pairs']
    old=pd.read_csv(src/'frames.csv')
    prior=old.pivot(index='view',columns='arm',values='psnr')
    new=pd.read_csv(J/'measure/Frozen30'/(tag+'.csv'))
    current=new[new.split=='held'].pivot(index='view',columns='arm',values='psnr')
    assert list(prior.index)==list(current.index)
    for a,b in [('D19','D19'),('Geo','Geo22'),('Bound30','Prior22')]:
        assert np.max(np.abs(current[b]-prior[a]))<1.e-5
    q=current.copy();q['Birth22']=prior.Birth;q['Color22']=prior.Color
    q['birth_change22']=q.Birth22-q.D19
    q['tangent_after_birth22']=q.Geo22-q.Birth22
    q['color_before_tangent22']=q.Color22-q.Birth22
    q['color_after_tangent22']=q.Prior22-q.Geo22
    q['interaction22']=q.color_after_tangent22-q.color_before_tangent22
    q['geometry_path_change']=q.Frozen23-q.Geo22
    q['color23']=q.Native23-q.Frozen23
    q['head23']=q.Head23-q.Native23
    q['aggregate']=q.Native23-q.D19
    assert (q['aggregate']-(q.birth_change22+q.tangent_after_birth22+q.geometry_path_change+q.color23)).abs().max()<1.e-10
    q.insert(0,'scene',s)
    return q.reset_index()

def main():
    all_data=pd.concat([long_scene(s) for s in ('scan97','horse')],ignore_index=True)
    publish(all_data,'long_path.csv')
    avg=all_data.drop(columns=['view']).groupby('scene').mean().reset_index()
    publish(avg,'long_path_mean.csv')
    print(avg.round(7).to_string(index=False))
if __name__=='__main__':main()

