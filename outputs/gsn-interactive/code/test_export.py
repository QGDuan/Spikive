"""Run from test_single.cjs / test_browser.cjs outputs in the current working directory."""
from pathlib import Path
from plyfile import PlyData
import numpy as np

folder=Path(__file__).resolve().parents[1]/'models'
def vertices(p):
    return PlyData.read(str(p))['vertex'].data

def run():
    original=vertices(folder/'拖入试用_scan97.ply')
    cut=vertices('reimport.ply')
    ids=np.sort(vertices(folder/'can_single.ply')['gaussian_id'])
    assert len(ids)==len(cut)==8938
    assert original.dtype==cut.dtype
    for key in original.dtype.names:
        if key.startswith(('gsn_dst_', 'gsn_w_', 'gsn_count')):continue
        assert np.array_equal(cut[key],original[key][ids]),key
    new_id=np.full(len(original),-1)
    new_id[ids]=np.arange(len(ids))
    for i,src in enumerate(ids):
        kept=[]
        for j in range(original['gsn_count'][src]):
            new=new_id[original[f'gsn_dst_{j}'][src]]
            if new>=0:kept.append((new,original[f'gsn_w_{j}'][src]))
        assert len(kept)==cut['gsn_count'][i]
        for k,(dest,w) in enumerate(kept):
            assert cut[f'gsn_dst_{k}'][i]==dest and cut[f'gsn_w_{k}'][i]==w
    print('original scalar values and remapped internal edges match',len(cut),int(cut['gsn_count'].sum()))
    browser=vertices('check_export.ply')
    ref=vertices(folder/'can_both.ply')
    for x in ('x','y','z','red','green','blue','gaussian_id'):
        assert np.array_equal(browser[x],ref[x]),x
    print('two cans XYZ + RGB + Gaussian IDs match',len(browser))
    print('PASS')
if __name__=='__main__':run()
