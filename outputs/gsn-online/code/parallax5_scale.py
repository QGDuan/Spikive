"""Optional calibrated stereo range-to-SfM scale. No calibration is assumed.

This helper does not run in the real eight-scene audit. Callers supply two
physical camera bearings per match, corrected for lens distortion and mapped
back through the virtual-to-physical rotations. The input IDs must identify
the same physical exposure and the same world point in each correspondence.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StereoMatch:
    exposure: str
    track: int
    projection: str
    left_dir: np.ndarray
    right_dir: np.ndarray
    sfm_range: float


def unit(a):
    a = np.asarray(a,dtype='f8')
    if a.shape!=(3,) or not np.isfinite(a).all() or np.linalg.norm(a)<1.e-12:
        raise ValueError('expected a finite nonzero bearing')
    return a/np.linalg.norm(a)


def rotation(a):
    a = np.asarray(a,dtype='f8')
    if a.shape!=(3,3) or not np.allclose(a.T@a,np.eye(3),atol=1.e-7,rtol=0.) or np.linalg.det(a)<0:
        raise ValueError('expected a calibrated proper rotation')
    return a


def physical_bearing(uv,K,virtual_to_physical):
    """For undistorted virtual pinhole pixels. K is fx, fy, cx, cy."""
    fx,fy,cx,cy = K
    if min(fx,fy)<=0:
        raise ValueError('positive focal lengths required')
    return unit(rotation(virtual_to_physical)@np.array([(uv[0]-cx)/fx,(uv[1]-cy)/fy,1.]))


def metric_range(match, right_origin_left_m, right_to_left):
    """Return the Euclidean distance to the midpoint of two closest ray points."""
    B = np.asarray(right_origin_left_m,dtype='f8')
    if B.shape!=(3,) or not np.isfinite(B).all() or np.linalg.norm(B)<1.e-12:
        raise ValueError('physical right camera centre in the left frame required')
    d = unit(match.left_dir)
    q = rotation(right_to_left)@unit(match.right_dir)
    a,_,rank,_ = np.linalg.lstsq(np.column_stack([d,-q]),B,rcond=1.e-10)
    if rank<2 or min(a)<=0:
        raise ValueError('parallel rays or point behind camera')
    midpoint = .5*(a[0]*d+B+a[1]*q)
    return float(np.linalg.norm(midpoint))


def scale_by_exposure(matches,right_origin_left_m,right_to_left,fit_exposures):
    """Fit using specified physical exposure IDs. Test IDs only score the scale.

    Collapse A/B and any other virtual duplicates *before* computing a median
    over points per time. Each time contributes one scalar irrespective of
    how many matches or virtual projections it supplied.
    """
    fit_ids = set(map(str,fit_exposures))
    by_time,used = {},set()
    for m in sorted(matches,key=lambda x:str(x.projection)):
        k = (str(m.exposure),int(m.track))
        if k in used:
            continue
        used.add(k)
        if m.sfm_range<=0 or not np.isfinite(m.sfm_range):
            raise ValueError('same left optical centre and positive Euclidean SfM range required')
        ratio = metric_range(m,right_origin_left_m,right_to_left)/m.sfm_range
        by_time.setdefault(k[0],[]).append(ratio)
    if not fit_ids or not fit_ids<=set(by_time):
        raise ValueError('unknown or empty calibration time subset')
    medians = {k:float(np.median(v)) for k,v in by_time.items()}
    mpu = float(np.median([medians[k] for k in sorted(fit_ids)]))
    val = [abs(v/mpu-1) for k,v in medians.items() if k not in fit_ids]
    return dict(metres_per_unit=mpu,fit_count=len(fit_ids),test_count=len(val),
                unique_matches=len(used),per_time=medians,
                test_median_relative_error=float(np.median(val)) if val else None)
