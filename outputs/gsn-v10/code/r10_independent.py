"""Proof that released teacher PLYs differ in nonsemantic geometry and radiance,
not merely the 32 semantic columns. Requires no CUDA or source scenes.
"""
import time,sys,json
from pathlib import Path
import numpy as np
from r10_pack import ROOT,STORE,base,restore,SCENES,ARMS
def count_bits(a,b):
    differ=np.not_equal(a.view('<u4'),b.view('<u4'))
    return int(np.count_nonzero(differ.any(1))),int(np.count_nonzero(differ))
def record(sc,key,h,x,b):
    n=len(x);pos=x[:,:3]-b[:,:3]
    rows,cells=count_bits(x[:,:61],b[:,:61])
    cols=lambda z:np.column_stack([z[:,:3],z[:,54:61]])
    geo=cols(x);ref_geo=cols(b)
    cfg=json.loads((STORE/sc/f'{key}.json').read_text())
    meta=dict(scene=sc,teacher=key,method='safe_'+key,points=n,bytes=len(h)+x.nbytes,ply_sha=base.file_digest(h,x),
        feature_sha=base.sha(x[:,61:93]),c0_61_sha=base.sha(x[:,:61]),geometry_sha=base.sha(geo),xyz_sha=base.sha(x[:,:3]),
        rgb_c0_61_sha=base.sha(b[:,:61]),rgb_geometry_sha=base.sha(ref_geo),rgb_feature_sha=base.sha(b[:,61:93]),
        changed_first61_rows=rows,changed_first61_values=cells,changed_geometry_rows=count_bits(geo,ref_geo)[0],
        changed_xyz_rows=count_bits(x[:,:3],b[:,:3])[0],changed_alpha_rows=count_bits(x[:,54:55],b[:,54:55])[0],
        changed_scale_rows=count_bits(x[:,55:57],b[:,55:57])[0],changed_rot_rows=count_bits(x[:,57:61],b[:,57:61])[0],
        changed_dc_rows=count_bits(x[:,6:9],b[:,6:9])[0],changed_sh_rows=count_bits(x[:,9:54],b[:,9:54])[0],
        changed_semantic_rows=count_bits(x[:,61:93],b[:,61:93])[0],changed_old_snn_rows=count_bits(x[:,93:],b[:,93:])[0],
        rms_xyz=float(np.sqrt(np.mean(np.sum(pos**2,axis=1),dtype='f8'))),max_xyz=float(np.linalg.norm(pos,axis=1).max()),
        avg_abs_dc=float(np.abs(x[:,6:9]-b[:,6:9]).mean()),sem_steps=cfg['semantic_steps'],sem_views=len(cfg['semantic']),
        independent_steps=cfg['steps'],rgb_parent=cfg['parent_sha'],rgb_order=cfg['order_sha'])
    assert meta['changed_xyz_rows']>0 and meta['changed_dc_rows']>0 and meta['changed_semantic_rows']>0
    assert meta['changed_sh_rows']==meta['changed_old_snn_rows']==0
    assert meta['feature_sha']==cfg['feature_sha']
    return meta
def check(allrows):
    for sc in SCENES:
        group=[q for q in allrows if q['scene']==sc]
        for col in ('ply_sha','feature_sha','c0_61_sha','geometry_sha','xyz_sha'):
            assert len({q[col]for q in group})==len(group),(sc,col)
        for col in ('rgb_parent','rgb_order','rgb_geometry_sha','points'):
            assert len({q[col]for q in group})<=1,(sc,col)
def run():
    dst=ROOT/'metrics/r10_independent.csv'
    seen={};deadline=time.monotonic()+4200
    while len(seen)<32:
        update=False
        for sc in ('garden','horse','room','scan97','lounge','truck','bonsai','scan24'):
            items=[k for k in ARMS[1:] if (sc,k)not in seen and (STORE/sc/f'{k}.json').exists()]
            if not items:continue
            h,b=restore(sc,'safe_rgb')
            for k in items:
                hh,x=restore(sc,'safe_'+k)
                assert hh==h
                q=record(sc,k,h,x,b)
                seen[sc,k]=q
                check(list(seen.values()))
                base.write_csv(dst,list(seen.values()))
                print(len(seen),sc,k,q['points'],q['changed_first61_rows'],q['changed_xyz_rows'],q['changed_dc_rows'],q['feature_sha'],q['geometry_sha'],flush=True)
                update=True
                del x
            del b
        if not update:
            if time.monotonic()>=deadline:raise RuntimeError('unfinished branch archive')
            time.sleep(4.)
if __name__=='__main__':run()
