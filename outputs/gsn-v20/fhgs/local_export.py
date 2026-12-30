"""Optional post-hoc intervention. Compare with D19 and Both before using."""
import argparse,tempfile
from cold20 import setup_one,array,export_arrays
from local20 import *

def main():
    p=argparse.ArgumentParser()
    p.add_argument('scene',choices=SCENES)
    p.add_argument('teacher',choices=FIELDS)
    p.add_argument('stage',choices=PAIR)
    p.add_argument('kept',choices=SWITCH)
    p.add_argument('dest',type=Path)
    a=p.parse_args();s,t=a.scene,a.teacher
    driver=setup()
    with tempfile.TemporaryDirectory() as td:
        b,root=setup_one(s,t,td)
        src=initial(s,t)
        m,ix=field(s,t,a.stage,src)
        recover(m,src[0],ix,src[2],a.kept)
        rec,=[r for r in read(LOCAL/'fields.csv')if (r['scene'],r['teacher'],r['stage'],r['kept'])==(s,t,a.stage,a.kept)]
        for k,tag in [('_features_dc','dc'),('_opacity','opacity'),('_semantic','feature')]:
            assert sha(getattr(m,k).cpu().numpy())==rec[tag]
        h,x,raw=array(m,ix,b)
        assert np.array_equal(x[:,61:].view('u4'),b[1][raw,61:].view('u4'))
        print(export_arrays(s,t,a.stage+'_'+a.kept,a.dest,h,x,raw,root))
if __name__=='__main__':main()

