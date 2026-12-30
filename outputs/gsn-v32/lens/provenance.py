"""One full precision file for each step of a camera, with hashes linking it back to the source."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import pandas as pd
import json,hashlib
L=Path(__file__).resolve().parent;N=L.parent
read=lambda p:json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def src(p):return dict(path=str(p),sha256=digest(p))
def main():
    meta=pd.read_csv(N/'data/native_check/optics.csv',float_precision='round_trip').set_index('scene')
    cal=read(N/'data/calibration.json');TT=read(L/'radial.json')
    here=Path((_sp_data + '/gsn-v24/ssd/sfm'))
    out={}
    for s,q in sorted(cal.items()):
        old=meta.loc[s]
        file=N/'accurate'/s/'input.json'
        c=read(file);t=next(iter(c['cameras'].values()))
        sel=here/old.selected
        rect=here/s/'rect/sparse'
        if not (rect/'cameras.bin').is_file():rect=here/s/'rect'
        assert (here/s/'database.db').is_file()
        row=dict(scene=s,raw_directory=q['root'],size=q['native'][1:3],
            init=dict(database=str(here/s/'database.db'),EXIF=bool(old.prior_focal),f=old.db_initial_f,k=old.db_initial_k),
            estimated=dict(intrinsics=src(sel/'cameras.bin'),poses=src(sel/'images.bin'),model='SIMPLE_RADIAL',f_cx_cy_k=q['native'][3:]),
            rectified=dict(intrinsics=src(rect/'cameras.bin'),poses=src(rect/'images.bin'),model='PINHOLE',size=q['rect'][1:3],K=q['rect'][3:]),
            active=dict(training_manifest=src(file),size=t['size'],source_size=t['image_size'],K=t['K'],source_projection=t['model'],safe_zoom=t['safe_zoom'],
                         pinhole_K_normalized=[k/t['size'][i%2]for i,k in enumerate(t['K'])]))
        if s in TT:
            f,k1,k2=TT[s]['fit'];cx,cy=q['native'][4:6]
            row['active']['raw_f_cx_cy_k1_k2']=[f,cx,cy,k1,k2]
            row['active']['parameters_from']='Estimated from training tracks in the local world frame'
        else:
            row['active']['parameters_from']='Original release PINHOLE, scale both axes without another radial correction'
        if (L/'align'/s/'camera.json').exists():
            original=read(L/'align'/s/'camera.json')
            row['published']=dict(camera=src(L/'official'/s/'cameras.bin'),poses=src(L/'official'/s/'images.bin'),
                reference_size=original['native_size'],K=original['native_K'],model='PINHOLE')
            if s in TT:
                m=read(L/f'paired_{s}.json')
                row['published'].update(actual_image_size=m['actual_size'],actual_K=m['effective_K'],used_for='external check only')
        out[s]=row
    assert len(out)==12
    (L/'full_precision.json').write_text(json.dumps(dict(convention='K=[fx,fy,cx,cy], pixel centers begin at (0.5,0.5), size=[width,height]',scenes=out),indent=1,allow_nan=False)+'\n')
    print('12 camera paths, including original and rectified binary intrinsics/poses')
if __name__=='__main__':main()
