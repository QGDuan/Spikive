"""Audit static training inputs independently of the GSN segmentation labels."""
from collections import Counter
from types import SimpleNamespace as NS
from pathlib import Path
import hashlib, json, csv, random
import numpy as np
from plyfile import PlyData
from input5_geometry import SCENES, RUN, M, OUT, workspace, calibration
from input5 import KeyframeSampler, load, keyframe_scores, observation


def save(name,rows):
    with (M/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def q(x,quantile=.5):
    return float(np.quantile(x,quantile)) if len(x) else None


def avg(x):
    return float(np.mean(x)) if len(x) else None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retriangulate(d,images):
    """Check transfer of scan24's supplied 2D track IDs within training photos only.

    Estimate a 3D location for each repeated ID, leaving *each* query ray out
    of that estimate. The registered camera poses are still the original ones.
    Derived positions are audit-only and never promoted into supervised targets.
    """
    ids,views,uv=[],[],[]
    for j,name in enumerate(d['names']):
        frame=images[name]
        sel=frame.point3D_ids>=0
        ids.extend(frame.point3D_ids[sel])
        views.extend([j]*int(sel.sum()))
        uv.extend(frame.xys[sel])
    views,uv=np.array(views),np.array(uv)
    pairs=np.column_stack((ids,views))
    _,which=np.unique(pairs,return_index=True,axis=0)
    views=views[which]
    uv=uv[which]
    keys,index,lens=np.unique(np.asarray(ids)[which],return_inverse=True,return_counts=True)
    used=lens[index]>=3
    index=index[used]
    views=views[used]
    uv=uv[used]
    R,C,K=[d[k][views] for k in ('rot','centers','K')]
    local=np.column_stack(((uv-K[:,2:])/K[:,:2],np.ones(len(views))))
    rays=np.einsum('nij,ni->nj',R,local)
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    # Minimize the sum of squared point-to-ray-line distances.
    A=np.eye(3)[None,:,:]-np.einsum('ni,nj->nij',rays,rays)
    b=np.einsum('nij,nj->ni',A,C)
    a_sum,b_sum=np.zeros((len(keys),3,3)),np.zeros((len(keys),3))
    np.add.at(a_sum,index,A)
    np.add.at(b_sum,index,b)
    a,b=a_sum[index]-A,b_sum[index]-b
    ok=np.linalg.cond(a)<1.e10
    loc=np.linalg.solve(a[ok],b[ok,...,None]).squeeze(2)
    xyz=np.einsum('nij,nj->ni',R[ok],loc-C[ok])
    p=xyz[:,:2]/xyz[:,2:]*K[ok,:2]+K[ok,2:]
    e=np.linalg.norm(p-uv[ok],axis=1)
    e=e[xyz[:,2]>0]
    result=dict(registered_train_photos=int(len(d['names'])),track_ids=int(len(keys)),
                multi_view_tracks=int((lens>=2).sum()),three_view_tracks=int((lens>=3).sum()),
                held_rays=int(len(views)),positive_depth_rays=int(len(e)),
                reprojection_leave_one_ray_median_px=q(e),reprojection_leave_one_ray_p90_px=q(e,.90),
                calibration_held_out=False,training_target=False)
    (M/'input5_scan24_reprojection.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def check_scene(sc):
    d=load(sc)
    ws=workspace(sc)
    source=ws/'points3d_with_features.ply'
    ply=PlyData.read(source)['vertex'].data
    xyz=np.stack([ply[c] for c in 'xyz'],1)
    f=np.stack([ply[f'semantic_{k}'] for k in range(32)],1)
    assert np.isfinite(xyz).all() and np.isfinite(f).all()
    assert np.all(np.linalg.norm(f,axis=1)>0)
    paired = len(d['xyz'])>0
    delta=None
    if paired:
        # Six decimals written by FeatureFusion plus FP32 PLY quantization.
        expected=np.round(d['xyz'],6).astype('f4')
        delta=float(np.max(np.abs(d['xyz']-xyz)))
        assert np.allclose(xyz,expected,rtol=0,atol=1.e-6)
    C=d['centers']
    pairwise=np.linalg.norm(C[:,None,:]-C[None,:,:],axis=2)
    np.fill_diagonal(pairwise,np.inf)
    closest=pairwise.min(axis=1)
    axes=d['rot'][:,2,:]
    alignment=np.arccos(np.clip((axes*axes[pairwise.argmin(1)]).sum(1),-1,1))*180/np.pi
    cams,images,ready=calibration(ws)
    if sc=='scan24':
        retriangulate(d,images)
    raw=len(list((ws/'images').glob('*.png')))
    n=len(ready)
    items,sim=keyframe_scores(d,ws/'images_undistorted')
    assert len(items)==n and ready==list(d['names'])
    t={'room':8500,'scan97':10000,'scan24':5000}.get(sc,5500)
    photos=[NS(image_name=name,uid=i) for i,name in enumerate(ready)]
    pool=NS(ready_cameras=lambda _:photos,get_camera=lambda k:photos[k])
    policy=KeyframeSampler(pool,items,sim,seed=24)
    rng=random.Random(24)
    baseline=[]
    while len(baseline)<t:
        order=ready.copy()
        rng.shuffle(order)
        baseline.extend(order)
    baseline=baseline[:t]
    alternative=[policy.next_camera().image_name for _ in range(t)]
    counts0=Counter(baseline)
    counts1=Counter(alternative)
    def digest(seq):
        return hashlib.sha256(''.join(n+'\n' for n in seq).encode()).hexdigest()
    # Split membership for retrospective reporting only, after both plans have
    # been constructed. Never used in input5.py or in the model construction.
    ev={23,43} if sc=='scan24' else set(json.loads((RUN/'scenes'/sc/'meta.json').read_text())['pair'])
    if sc=='scan97':
        ev.update({1,14})
    overlaps=sorted(set(map(int,ready))&ev)
    temporal=json.loads((OUT.parent/'gsn-lab/tokens/manifest.json').read_text())[sc]['views']
    assert set(temporal).issubset(set(map(int,ready))) and set(temporal).isdisjoint(ev)
    rec=[]
    seen=[]
    for i,r in enumerate(items):
        name=r['name']
        s=observation(d,i)
        feat=ws/'semantics'/(name+'.pt')
        path=ws/'images_undistorted'/images[name].name
        uv=d['uv'][s]
        duplicate_uv=len(uv)-len(np.unique(uv,axis=0))
        duplicate_pix=len(uv)-len(np.unique(np.floor(uv),axis=0))
        ids=sum(int(k>=0) for k in images[name].point3D_ids)
        if paired:
            seen.append(set(d['track'][s]))
        rec.append(dict(scene=sc,**r,uid=i,width=int(d['dim'][i,0]),height=int(d['dim'][i,1]),
                   center_x=C[i,0],center_y=C[i,1],center_z=C[i,2],nearest_baseline=closest[i],
                   nearest_axis_angle_deg=alignment[i],track_links=ids,valid_depth=len(uv),
                   repeated_uv=duplicate_uv,repeated_pixel=duplicate_pix,
                   median_z=q(d['z'][s]),median_reprojection_px=q(d['error'][s]),
                   median_parallax_deg=q(d['angle'][s]),median_reliability=q(d['w'][s]),
                   test_camera=int(int(name) in ev),token_camera=int(int(name) in temporal),
                   uniform_steps=counts0[name],keyframe_steps=counts1[name],
                   photo_sha256=sha(path),tensor_bytes=feat.stat().st_size))
    def rcol(name):
        return np.array([r[name] for r in rec if r[name] is not None])
    def projected(seq,key):
        lut={r['name']:r[key] for r in rec}
        return float(np.mean([lut[k] for k in seq]))
    def overlap(seq):
        if not paired:
            return None
        seq=[ready.index(n) for n in seq]
        # Cache pairwise Jaccard, do not recount a track seen twice in a frame.
        j=np.array([[len(a&b)/max(1,len(a|b)) for b in seen] for a in seen])
        return float(j[seq[1:],seq[:-1]].mean())
    subset = dict(scene=sc,registered=len(images),input_png=raw,ready=n,
                  candidate_photos=len(list((ws/'images_undistorted').glob('*.png'))),
                  evaluation_camera_overlap=','.join(map(str,overlaps)),token_test_overlap=len(ev&set(temporal)),
                  duplicate_photo_sha256=n-len(set(rcol('photo_sha256'))),
                  duplicate_camera_centers=n-len(np.unique(C,axis=0)),
                  exposure_ids_from_metadata=False,ply_points=len(ply),ply_unique_xyz=len(np.unique(xyz,axis=0)),
                  ply_unique_features=len(np.unique(f,axis=0)),ply_unique_xyz_f=len(np.unique(np.column_stack((xyz,f)),axis=0)),
                  ply_colmap_max_abs=delta,ply_sha256=sha(source),
                  sparse_available=paired,sparse_points=len(d['pids']),
                  sparse_unique_xyz=len(np.unique(d['xyz'],axis=0)),track_links=int(d['linked'].sum()),
                  valid_depth=len(d['z']),repeated_uv=int(rcol('repeated_uv').sum()),
                  repeated_pixel=int(rcol('repeated_pixel').sum()),
                  track_length_median=q(d['length']),track_support_ge3=avg(d['times_all']>=3),
                  stored_error_mean_px=avg(d['point_error']),reproj_mean_px=avg(d['error']),
                  reproj_p50_px=q(d['error']),reproj_p90_px=q(d['error'],.9),reproj_p99_px=q(d['error'],.99),
                  parallax_p10_deg=q(d['angle'],.1),parallax_p50_deg=q(d['angle']),
                  low_parallax_under_3deg=avg(d['angle']<3),weight_p50=q(d['w']),
                  z_p25=q(d['z'],.25),z_p50=q(d['z']),z_p75=q(d['z'],.75),
                  nearest_baseline_p50=q(closest),nearest_baseline_over_z=q(closest)/q(d['z']) if paired else None,
                  nearest_axis_p50_deg=q(alignment),grid_coverage=avg(rcol('grid_coverage')),
                  grid_upper=avg(rcol('grid_upper')),grid_lower=avg(rcol('grid_lower')),
                  lap_p10=q(rcol('lap_var'),.1),lap_p50=q(rcol('lap_var')),lap_p90=q(rcol('lap_var'),.9),
                  sharp_p10=q(rcol('sharp'),.1),sharp_p50=q(rcol('sharp')),sharp_p90=q(rcol('sharp'),.9),
                  uniform_mean_sharp=projected(baseline,'sharp'),keyframe_mean_sharp=projected(alternative,'sharp'),
                  uniform_mean_info=projected(baseline,'information'),keyframe_mean_info=projected(alternative,'information'),
                  uniform_jaccard=overlap(baseline),keyframe_jaccard=overlap(alternative),
                  keyframe_min=int(min(counts1.values())),keyframe_max=int(max(counts1.values())),steps=t,
                  uniform_digest=digest(baseline),keyframe_digest=digest(alternative))
    print(sc,n,subset['reproj_mean_px'],subset['grid_coverage'],subset['low_parallax_under_3deg'],flush=True)
    return subset,rec


if __name__=='__main__':
    rows,photos=[],[]
    for sc in SCENES:
        subset,rec=check_scene(sc)
        rows.append(subset)
        photos.extend(rec)
    save('input5_summary.csv',rows)
    save('input5_views.csv',photos)
