"""Synthetic unit checks and independent actual-observation perturbation tests."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import parallax5 as P
from parallax5_run import SCENES, METRICS, root, score
from parallax5_scale import StereoMatch, physical_bearing, scale_by_exposure, metric_range


def R_x(degrees):
    c,s=np.cos(np.radians(degrees)),np.sin(np.radians(degrees))
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])


def pinhole(x,k):
    return x[:2]/x[2]*k[:2]+k[2:]


def synthetic():
    k=np.array([500.,540.,400.,300.])
    x=np.array([.2,-.1,4.])
    def emit(name,exposure,sensor,dx,angle=0.):
        C=np.array([dx,0.,0.])
        R=R_x(angle)
        v=pinhole(R@(x-C),k)
        return P.View(name,exposure,sensor,R,C,k,np.array([1234]),np.array([v]))
    views=[emit('A','one','L',.1),emit('B','one','L',.1,18.),
           emit('C','one','R',.165), emit('D','two','L',.5),
           emit('E','three','L',-.5),emit('F','four','L',.1)]
    a=P.collect(views)
    assert len(a.track)==5 and len(set(a.shot))==4
    # Distinct exposures from a stationary optical centre are not coalesced.
    assert list(a.frame)==[5,0,2,4,3]
    fold_id=a.shot[a.frame==0][0]
    res=P.fold(a,fold_id)
    assert len(res['track'])==2 and np.all(res['times']==3)
    assert np.max(res['equal'])<1.e-8 and np.max(res['robust'])<1.e-8
    # Changing the second virtual projection cannot double the fit weight.
    bad=views.copy()
    bad[1]=replace(bad[1],uv=bad[1].uv+700)
    for key,values in P.validate(views).items():
        np.testing.assert_array_equal(values,P.validate(bad)[key])
    # A single other timestamp, even with L/R observations, is insufficient.
    z=P.validate(views[:4])
    assert np.all(z['times']==1) and np.isnan(z['equal']).all()
    # Geometrically parallel rays produce a numerical abstention.
    z=P.validate([emit(str(i),str(i),'L',0.) for i in range(3)])
    assert np.isnan(z['equal']).all() and np.isnan(z['robust']).all()
    # Invalid target projection remains in denominators.
    r=np.array([.5,1.,np.inf,np.nan])
    z=dict(times=np.array([2,2,2,1]),angle=np.array([1.,5.,6.,0.]),equal=r,robust=r)
    before,after,*_=list(score('test',z))
    assert (before['predicted'],before['under2px_all'])==(3,.5)
    assert after['predicted']==2 and after['nonpositive_or_invalid_target']==1
    assert after['under2px_all']==.25 and np.isinf(after['p90_px'])


def stereo():
    K=np.array([510.,525.,400.,300.])
    B=np.array([.065,0.,0.])
    r=R_x(4.)
    matches=[]
    for j,truth in enumerate([.25,.25,.375]):
        for k in range(1+j):
            p=np.array([.2+.1*k,.25-.1*j,1.5+.25*k])
            for label,angle in [('A',0.),('B',18.)]:
                virt=R_x(angle)
                L=physical_bearing(pinhole(virt.T@p,K),K,virt)
                R=physical_bearing(pinhole(virt.T@r.T@(p-B),K),K,virt)
                m=StereoMatch(str(j),k,label,L,R,np.linalg.norm(p)/truth)
                np.testing.assert_allclose(metric_range(m,B,r),np.linalg.norm(p),atol=1.e-12)
                matches.append(m)
    estimate=scale_by_exposure(matches,B,r,{'0','1'})
    assert estimate['unique_matches']==6 and estimate['fit_count']==2 and estimate['test_count']==1
    assert abs(estimate['metres_per_unit']-.25)<1.e-10
    assert abs(estimate['test_median_relative_error']-.5)<1.e-10
    try:
        metric_range(replace(matches[0],right_dir=r.T@matches[0].left_dir),B,r)
    except ValueError:pass
    else:raise AssertionError('parallel stereo pair')


def verify(sc):
    views=P.colmap_views(root(sc))
    obs=P.collect(views)
    group=int(np.argmax(np.bincount(obs.shot)))
    held=obs.shot==group
    changed=replace(obs,uv=obs.uv.copy(),K=obs.K.copy(),C=obs.C.copy())
    changed.uv[held]+=np.array([650.,-230.])
    changed.C[obs.frame[held]]+=1.
    changed.K[obs.frame[held],:2]*=1.4
    fit=P.fit_reference
    models=[]
    def watch(refs,*args,**kw):
        assert group not in refs.shot
        result=fit(refs,*args,**kw)
        models.append(result)
        return result
    with patch.object(P,'fit_reference',side_effect=watch):
        x=P.fold(obs,group)
        y=P.fold(changed,group)
    assert len(models)==2
    for k,v in models[0].items():
        np.testing.assert_array_equal(v,models[1][k])
    assert not np.allclose(x['equal'],y['equal'],equal_nan=True)
    with np.load(METRICS/f'parallax5_{sc}.npz',allow_pickle=False) as z:
        for k,v in x.items():
            target=z[k][z['shot']==group]
            if v.dtype.kind=='f':
                # Cached runs can use a different BLAS. The in-process
                # perturbation test above still requires exact equality.
                np.testing.assert_allclose(v,target,atol=1.e-8,rtol=1.e-9,equal_nan=True)
            else:
                np.testing.assert_array_equal(v,target)
        assert np.all(np.isnan(z['equal'][z['times']<2]))
        assert np.all(np.isnan(z['robust'][z['times']<2]))
        print(sc,'held',group,'observations',len(x['equal']),'invariant')


if __name__=='__main__':
    synthetic()
    stereo()
    for sc in SCENES:
        verify(sc)
    print('Projection grouping, stereo range, degeneracy and perturbation checks passed.')
