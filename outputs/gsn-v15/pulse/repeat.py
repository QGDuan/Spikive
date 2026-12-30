"""Identify numerical run-to-run spread in the unchanged scan97 DINOv3 learner."""
from run import *
def compare(x,y):
 assert x.shape==y.shape
 return {'n':x.size,'changes':int((x!=y).sum()),'max':float(np.max(np.abs(x.astype(float)-y))),'first_sha':sha(x),'second_sha':sha(y)}
d=R/'old/scan97_dinov3'
with np.load(R/'paired/one.npz')as a,np.load(d/'v12cue/scan97_dinov3.npz')as b:
 assert set(a.files)==set(b.files)
 diff={k:compare(a[k],b[k])for k in a.files}
result={'task':'scan97_dinov3','input':diff,'W':compare(np.fromfile(R/'paired/one.aff','u1'),np.fromfile(d/'learn/srisk8/scan97_dinov3.aff','u1'))}
(Z/'checks/repeat.json').write_text(json.dumps(result,indent=1))
print('different tensors',[(k,v['changes'])for k,v in diff.items()if v['changes']])
print(result['W'])
