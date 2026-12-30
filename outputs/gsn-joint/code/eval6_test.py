"""Projection pipeline smoke test. Includes 4 methods in two shader passes."""
import tempfile,os,hashlib
from pathlib import Path
import numpy as np
import eval6 as E

def test():
    E.TMP.mkdir(parents=True,exist_ok=True)
    os.environ['GSN5_TMP']=str(E.TMP)
    with tempfile.TemporaryDirectory(dir=E.TMP) as td:
        tmp=Path(td)
        q=E.tasks('scan97')
        assert len(q)==1
        x=E.reference('scan97')[0]
        d={}; empty=np.empty(0,'i4')
        for k,ids in [('null',empty),('v5',x),('singleton',x[:1]),('reverse',x[::-1])]:
            d[k+'__ids']=ids
            d[k+'__offsets']=np.array([0,len(ids)],np.int64)
        np.savez(tmp/'input.npz',**d)
        pred=E.unpack_predictions(tmp/'input.npz',len(q))
        scores=E.score_scene('scan97',pred,out=tmp/'results')
        assert len(scores)==16
        old=E.read_csv(E.BASE/'metrics/relief5_scan97.csv')
        for z in scores:
            if z['method']=='null':
                assert z['n']==z['px']==z['fp']==z['bleed']==0
                assert z['fn']==z['gt_px'] and z['iou']==0
            if z['method']in ('v5','reverse'):
                expected=next(r for r in old if int(r['view'])==z['view'])
                assert all(expected[k]==str(v)for k,v in z.items() if k not in ('arm','method'))
                with np.load(tmp/f"results/masks/scan97_0_{z['view']}.npz")as y:
                    assert np.array_equal(y['v5'],y['reverse'])
                    assert not y['null'].any()
                    assert int((y['negative']&y['v5']).sum())==z['bleed']
                    assert int(y['gt'].sum())==z['gt_px']
        for malformed in ([[2,2]],[[41]],[[0.,1.]],[],[[[-1]]]):
            try:E.checked_predictions({'broken':malformed},q,40)
            except ValueError:pass
            else:raise AssertionError('validation failed')
        for bad in ([-1,0],[0,0],[0,len(x),len(x)],[0.,len(x)]):
            np.savez(tmp/'bad.npz',foo__ids=x,foo__offsets=np.asarray(bad))
            try:E.unpack_predictions(tmp/'bad.npz',1)
            except ValueError:pass
            else:raise AssertionError('offset validation failed')
        print('PASS scan97 order invariance, 4 methods, empty projection, negative masks, ID/offset validation')
if __name__=='__main__':test()
