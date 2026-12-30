"""Stop the direct common-opacity gradient of semantic penalties, keep FHGS features frozen.
An optimization ablation, deliberately disconnected from the online graph decoder.
"""
def adjust(loss,pkg):
    a=pkg['rend_alpha'].clamp_min(.05)
    ratio=a.detach()/a
    out=loss.copy()
    old=loss['feature_gt']+loss['feature_cf']
    out['feature_gt']=.025*(pkg['rend_fgt_dist']*ratio).mean()
    out['feature_cf']=.025*(pkg['rend_fcf_dist']*ratio.square()).mean()
    out['total']=loss['total']+((out['feature_gt']+out['feature_cf'])-old)
    return out
def low_coverage(loss,pkg):
    """Apply only on poorly covered rays, not to every opaque foreground pixel."""
    a=pkg['rend_alpha'].clamp_min(.05)
    strength=((.90-a.detach())/.40).clamp(0,1)
    ratio=1.+strength*(a.detach()/a-1.)
    out=loss.copy()
    out['feature_gt']=.025*(pkg['rend_fgt_dist']*ratio).mean()
    out['feature_cf']=.025*(pkg['rend_fcf_dist']*ratio.square()).mean()
    out['total']=loss['total']+((out['feature_gt']+out['feature_cf'])-(loss['feature_gt']+loss['feature_cf']))
    return out
