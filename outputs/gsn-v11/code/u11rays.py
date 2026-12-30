"""Reproduce exactly the train-only ray and surface weights of V10, without instance data."""
from g10_physics import *
path=Path(os.environ['P11_TMP'])
if __name__=='__main__':
 refs={r['scene']:r for r in read(MET/'g10_rays.csv')}
 with tempfile.TemporaryDirectory()as td:
  ray=ob.build(Path(td))
  for sc in SC:
   p=path/f'rays/{sc}.npz'
   if p.exists():
    with np.load(p)as z:xy=z['xy'];peak=z['peak']
   else:xy,peak=collect(sc,ray)
   assert sha(xy)==refs[sc]['xy_sha'] and sha(peak)==refs[sc]['peak_sha']
   if not p.exists():save_npz(p,xy=xy,peak=peak,views=np.array(b.plan[sc]['train']))
   print(sc,len(peak[0]),flush=True)
