"""Cross-check the deployed appearance and 15-camera supervision tables."""
from render6_report import OUT,SCENES,write,vertices
from render6_apply import digest,apply
from teacher6 import Teacher6,SURFACE,ROOT
import csv,json,numpy as np
def verify():
    data=json.loads((OUT/'direction_manifest.json').read_text())
    rows=[];summary=[]
    for sc in SCENES:
        p,_=vertices(sc,'shared','relief')
        v=apply(sc,p)
        assert v is p and digest(p)==data[sc]['consensus']['after']
        try:apply(sc,p)
        except ValueError:pass
        else:raise AssertionError('double application')
        t=Teacher6(sc)
        with np.load(SURFACE/(sc+'.npz'))as z:mass=z['sum'];peak=z['max']
        assert digest(p[:,61:93])==t.meta['feature_sha256']
        prior=None
        for base,key in [('raw',''),('calibrated','calibrated_'),('consensus','consensus_')]:
            folder=SURFACE if not key else SURFACE.parent/f'surface_{base}'
            t.load_surface(folder)
            pth=ROOT/'logs'/f'teacher6_{key}{sc}.json'
            metadata=json.loads(pth.read_text())
            assert np.array_equal(mass,t.mass)and np.array_equal(peak,t.peak)
            assert t.views==[r['view']for r in metadata['cameras']]
            if key:
                expected=data[sc]['consensus']['after'if base=='consensus'else 'original']
                assert metadata['appearance_sha256']==expected
            for i,c in enumerate(metadata['cameras']):
                rows.append(dict(scene=sc,view=c['view'],method=base,**{k:v for k,v in c.items()if k!='view'}))
                assert abs(float(np.sum(t.photo[i]*t.mass[i],dtype='f8')/np.sum(t.mass[i],dtype='f8'))-c['weighted_quality'])<1.e-6
            if base=='calibrated':prior=t.photo
            if base=='consensus':
                assert prior is not None
                diff=t.photo-prior;visible=t.mass>0
                summary.append(dict(scene=sc,views=len(t.views),n=t.n,entries=int(diff.size),visible=int(visible.sum()),
                    changed=int(np.count_nonzero(diff)),same_mass=True,same_peak=True,
                    prior_quality=float((prior*mass).sum(dtype='f8')/mass.sum(dtype='f8')),
                    consensus_quality=float((t.photo*mass).sum(dtype='f8')/mass.sum(dtype='f8')),
                    avg_abs_delta=float(np.abs(diff[visible]).mean(dtype='f8'))))
        del p,v
    assert len(rows)==360 and len(summary)==8
    write(OUT/'surface_views.csv',rows);write(OUT/'surface_summary.csv',summary)
    print('rows',len(rows),'n',sum(r['n']for r in summary),'entries',sum(r['entries']for r in summary),'visible',sum(r['visible']for r in summary),
        'different quality',sum(r['changed']for r in summary))
    for k in ('raw','calibrated','consensus'):
        v=[r for r in rows if r['method']==k]
        print(k,'photo_mae',np.mean([r['rgb_mae']for r in v]),'weighted quality',np.mean([r['weighted_quality']for r in v]))
if __name__=='__main__':verify()
