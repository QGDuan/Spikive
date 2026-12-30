"""Directional errors within and beyond a fixed-width band. No model dependency.
Typical standalone use on each pair of boolean [H,W] masks:
    info = edge_metrics(gt, pred)
Repeated queries for the same gt can reuse masks via reference=reference_bands(gt).
"""
import numpy as np
import cv2
cv2.setNumThreads(1)
footprint=np.ones((3,3),'u1')
def inner(mask,k):
    x=cv2.erode(mask.view('u1'),footprint,iterations=k,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return mask & (x==0)
def reference_bands(gt):
    assert gt.dtype==np.bool_ and gt.ndim==2
    diag=float(np.hypot(*gt.shape))
    k,h=[max(1,round(diag*x))for x in (.02,.01)]
    rim=inner(gt,k)
    expanded=cv2.dilate(gt.view('u1'),footprint,iterations=k,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    outside=(expanded>0)&~gt
    return k,h,rim,outside,inner(gt,h),int(np.count_nonzero(gt))
def boundary_stats(ref,pred,k):
    pb=inner(pred,k)
    hit=int(np.count_nonzero(ref&pb))
    fn=int(np.count_nonzero(ref))-hit;fp=int(np.count_nonzero(pb))-hit
    return hit,fn,fp
def edge_metrics(gt,pred,reference=None):
    assert gt.dtype==pred.dtype==np.bool_ and gt.shape==pred.shape and gt.ndim==2
    k,h,rim,outside,thin,area=reference if reference is not None else reference_bands(gt)
    hit,fn,fp=boundary_stats(rim,pred,k)
    hit1,fn1,fp1=boundary_stats(thin,pred,h)
    n_in=hit+fn
    n_out=int(np.count_nonzero(outside)); n_core=area-n_in
    in_fn=n_in-int(np.count_nonzero(rim&pred))
    out_fp=int(np.count_nonzero(outside&pred))
    t=int(np.count_nonzero(gt&pred))
    core_fn=area-t-in_fn;far_fp=int(np.count_nonzero(pred))-t-out_fp
    assert min(hit,fn,fp,in_fn,out_fp,core_fn,far_fp)>=0
    assert n_out>0 and n_in>0 and in_fn<=n_in and out_fp<=n_out and core_fn<=n_core
    return dict(band_px=k,thin_px=h,band_hit=hit,band_fn=fn,band_fp=fp,boundary_iou=hit/(hit+fp+fn),
        boundary_precision=hit/max(1,hit+fp),boundary_recall=hit/(hit+fn),inner_pixels=n_in,outer_pixels=n_out,
        core_pixels=n_core,inner_fn=in_fn,outer_fp=out_fp,core_fn=core_fn,far_fp=far_fp,
        inner_miss=in_fn/n_in,outer_spill=out_fp/n_out,core_miss=core_fn/n_core if n_core else '',
        far_over_gt=far_fp/area,thin_hit=hit1,thin_fn=fn1,thin_fp=fp1,thin_iou=hit1/(hit1+fn1+fp1))
