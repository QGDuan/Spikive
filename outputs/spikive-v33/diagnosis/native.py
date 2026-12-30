"""Numerical parity control for the independent double-precision all-packet auditor."""
from check33 import *
native_fn=ct.CDLL(str(T/'receipt33.so')).check_exact
native_fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*16;native_fn.restype=ct.c_int
fields=names+['native_mismatch','native_margin','native_history_error','worst_drift','sum_drift','near_zero']
def operational(f,m,seed,d,arm):
    base=(d['x']-d['c'])*m['pair']+m['b']
    base+=d['z']*m['context']
    base+=d['cross']*m['crossB']
    base+=d['span']*m['span']
    base+=f.ctx.surface.clamp_max(0.)*m['surface']
    base+=d['near']*m['neighbors']
    base[~f.ctx.visible]=-1000.
    if not bool(f.ctx.visible[seed]):base.fill_(-1000.)
    return f.prepare(arm),cpu((d['x']*m['emit']).sigmoid()),cpu(base),cpu(d['debt'])
def exact(out,graph,W,B,amp,debt,m,permitted,wholecurve,native):
    live=permitted is not None
    params=np.array([m['G'],m['rho'],m['launch'],m['inhibit']if live else 0.,m['adapt']if live else 0.],dtype='f8')
    counters=np.zeros(len(fields),dtype='f8')
    w,a,b,d=native
    if live:b=b-np.float32(m['inhibit'])*d
    for arr in [w,a,b,d]:
        assert arr.flags.c_contiguous and arr.dtype==np.float32
    ret=native_fn(len(B),len(out['ids']),*map(ptr,(graph,W,amp,B,debt,out['ids'],out['ticks'],out['needs'],permitted,wholecurve,params,counters)),
                  w.ctypes.data,a.ctypes.data,b.ctypes.data,d.ctypes.data)
    assert ret==0,ret
    stats=dict(zip(fields,counters))
    stats['reported_history']=int(out['needs'].sum())
    stats['reported_active']=len(out['ids'])
    stats['depth']=int(out['ticks'][-1])
    assert stats['hard_error']==stats['history_hard']==0,stats
    assert stats['native_mismatch']==stats['native_history_error']==0,stats
    return stats
