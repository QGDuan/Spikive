"""No model weights. Test missing-checkpoint rejection, projection arithmetic, ray hashes,
and generic pulse plumbing against a labeled SAM1 control. Never writes a substitute SAM3 PLY."""
from m311 import *
from m311_backend import authorized_path
import u11lift as u
from r10_pack import restore
from p11prep import adj
import csv
def test():
 torch.set_num_threads(2)
 torch.manual_seed(611)
 with tempfile.TemporaryDirectory()as d:
  tmp=Path(d);f=tmp/'empty.pt'
  try:authorized_path(f)
  except FileNotFoundError:pass
  else:raise AssertionError
  report=shape_check()
  torch.save({'model':{}},f)
  try:Vision().load_frozen(f,'cpu')
  except ValueError as e:assert '449 required'in str(e)
  else:raise AssertionError
  report.update(reject_missing=True,reject_empty=True)
  # Synthetic checkerboard vectors are numerical fixtures only.
  frames=[dict(encoder=torch.randn(256,8,8),native=torch.randn(32,32,32))for _ in range(15)]
  report['projection_tests']={}
  for mode in ('native','joint','encoder'):
   B=fit(frames,mode)
   x=readout(frames[0],B)
   assert x.shape==(32,8,8)if mode=='encoder'else x.shape==(32,32,32)
   if mode=='native':assert x is frames[0]['native']
   else:assert B['W'].shape==(32,288 if mode=='joint'else 256)and torch.isfinite(x).all()
   report['projection_tests'][mode]=list(x.shape)
  sc='scan97'
  views,xy,peak,surface=inputs(sc,None)
  f=u.pull([r['native']for r in frames],[[800,1200]]*15,peak,surface,xy)
  head,A=restore(sc,'safe_rgb')
  assert len(f)==len(A)and A.shape[1]==110
  report.update(geometry_test='V10 safe_rgb',valid_rays_test=int(np.any(f,1).sum()))
  del A,f,xy,peak
  # Run the model-agnostic core on the genuine SAM1 field only, never mark this as SAM3.
  scroot=ROOT/'ply'/sc
  graph=tmp/'g.i32';adj(sc).tofile(graph)
  r=next(r for r in u.read(ROOT/'metrics/p11_U0symmetric_views.csv')if r['teacher']=='sam1'and r['scene']==sc)
  js="""const fs=require('node:fs');const [p,s,g,id,head]=process.argv.slice(1);
  const api=require(p);const q=JSON.parse(fs.readFileSync(s+'/sam1.json','utf8'));
  const a=api.decode(s,q,g,Number(id),head,true);console.log(JSON.stringify(a.meta))"""
  data=json.loads(subprocess.check_output(['node','-e',js,str(ROOT/'code/m311_click.cjs'),str(scroot),str(graph),r['picked'],str(ROOT/'models/r4sem')]))
  assert data['teacher']=='sam1'and data['ids_sha']==r['sha256']and data['n']==int(r['n']) and len(data['control']['feature'])==1536
  from r4_sem import unpack
  U,W=unpack((ROOT/f'models/r4sem/{sc}-sam1.bin').read_bytes())
  mu=np.array(data['control']['mean'])
  h=np.r_[1.,mu];y=np.r_[h,np.maximum(h@U,0)]@W
  err=np.max(np.abs(y/np.linalg.norm(y)-data['control']['feature']))
  assert err<1.e-5
  report.update(v4_control_max_error=float(err),v4_control_dim=len(y),sam3_semantics_tested=False)
  report['generic_pulse_test']=dict(teacher='sam1',scene=sc,matched_reference_ids=True,semantic_readout=True)
  print(json.dumps(report,indent=2))
if __name__=='__main__':test()
