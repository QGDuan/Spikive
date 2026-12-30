"""Add secondary directional error metrics. Verify every digit of any existing primary score."""
import tempfile,sys,json
from pathlib import Path
import numpy as np
from fresh14_sample import OUT,ROOT,N,table,csvread,sha
from edge14 import edge_metrics,reference_bands
import fresh14_rgb as rgb
def run(rev):
    tag='V'+rev
    original=rgb.measure
    supplement=[]
    def with_edge(row,gt,packed,bands,examples,plan):
        original(row,gt,packed,bands,examples,plan)
        pred=np.unpackbits(packed,count=gt.size).reshape(gt.shape).astype(bool)
        key=(row['idx'],row['view'],'edge')
        if key not in bands:bands[key]=reference_bands(gt)
        z=edge_metrics(gt,pred,reference=bands[key])
        assert z['boundary_iou']==row['boundary_iou']
        assert z['band_hit']==row['boundary_intersection']
        assert z['inner_fn']+z['core_fn']==row['fn']
        assert z['outer_fp']+z['far_fp']==row['fp']
        supplement.append({k:row[k]for k in ('revision','teacher','scene','idx','src','draw','view','source','size','mask_sha')}|z)
    rgb.measure=with_edge
    with tempfile.TemporaryDirectory(dir=rgb.TMP)as dest:
        fn=f'fresh14_{tag}_views.csv';qn=f'example_masks_{tag}.npz'
        if (OUT/fn).exists():
            rgb.OUT=Path(dest)
            for f in ('fresh14_plan.json','fresh14_rays.csv',f'fresh14_web_{tag}.json'):
                (rgb.OUT/f).symlink_to(OUT/f)
        rgb.main(rev)
        assert (rgb.OUT/fn).read_bytes()==(OUT/fn).read_bytes()
        with np.load(rgb.OUT/qn)as a,np.load(OUT/qn)as b:
            assert len(a.files)==32 and all(np.array_equal(a[k],b[k])for k in a.files)
    assert len(supplement)==452*N
    (OUT/f'edge_{tag}.csv').write_bytes(table(supplement))
    print('Boundary decomposition verified',tag,len(supplement))
if __name__=='__main__':run(sys.argv[1])
