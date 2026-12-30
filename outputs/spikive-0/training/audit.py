"""Post-export audit. Never used as training input. CPU only, no evaluation references or projections."""
from extract import *
import csv
import scipy.sparse as sp
def hd(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(2097152),b''):h.update(b)
 return h.hexdigest()
def boot(key):return json.loads((O/f'gsn-v33s-release/ray/boot{key}.js').read_text().split('\n')[0].split('=',1)[1].rstrip(';'))
ref8=read(O/'gsn-v34/origin14/exact/ray/learned.json')
ref20=read(O/'gsn-v35/studio/proof/release35.json')['hashes']
b8=boot(12)['packs'];b20=boot(33)['w14']
labels=O/'spikive-v33m/labels';plan=read(labels/'plan.json')['scenes']
def heat(K,s,x,f,c,peak):
 p=K/f'heat/{s}_sam2_A_64.npz'
 with np.load(p,allow_pickle=False)as z:
  n=len(x);assert int(z['N'])==n
  new=z['code'];assert len(new)==n;assert np.array_equal(np.bincount(new),z['size'])
  assert (new[np.linalg.norm(f,axis=1)==0]==0).all()
  S=sp.csr_matrix((np.sqrt(peak.sum(0)),(new,np.arange(n))),shape=(len(z['F']),n))
  mass=S.sum(1).A.ravel()
  F=(S@f)/np.maximum(1.e-6,mass[:,None]);fl=np.linalg.norm(F,axis=1);F/=np.maximum(1.e-6,fl[:,None])
  C=(S@c)/np.maximum(1.e-6,mass[:,None]);X=(S@x)/np.maximum(1.e-6,mass[:,None])
  err=max(float(np.max(abs(z[k]-v)))for k,v in [('F',F),('C',C),('X',X),('mass',mass),('fl',fl)])
  assert err<1.e-5,(s,err)
  return dict(heat_sha=hd(p),heat_err=err,heat_k=len(z['F']),heat_unassigned=int((new==0).sum()))
def spatial(K,s,n,xy,peak,views):
 tag=s+'_sam2';p=K/f'learn/spatial/{tag}';meta=read(p.with_suffix('.json'));assert meta['kind']=='spatial'
 assert hd(p.with_suffix('.idx'))==meta['idx'] and hd(p.with_suffix('.aff'))==meta['W']
 assert meta['view']==views and meta['feature']==read(Q/s/'sam2.json')['feature_sha']
 with np.load(K/f'spatial/{tag}.npz')as z:codes=z['code']
 assert codes.shape==(15,n) and sha(codes)==meta['cue']
 for j,v in enumerate(views):
  with np.load(K/f'spatial/{s}/{v}.npz')as z:
   H,W=z['shape'];parcel=z['xy'];cuts=z['sam2'];life=z['sam2_life']
   k=np.argmax(life[cuts][1:-1],0)+1
   cells=cuts[k,np.arange(len(k))][parcel]+1
   h,w=cells.shape;u,t=xy[j].astype('f4').T
   a=cells[np.minimum(h-1,(t*h/H).astype(int)),np.minimum(w-1,(u*w/W).astype(int))]
   assert np.array_equal(np.where(peak[j]>.0005,a,0),codes[j])
 return dict(spatial_k=meta['active'],spatial_sha=meta['cue'],spatial_frames=len(views))
def scene(s):
 new=s.startswith('d_');K=ex if new else D/'gsn-v34/full14'
 base=read(out/s/'base.json');n=base['n'];tag=s+'_sam2';fmeta=read(Q/s/'sam2.json')
 train=read((ex if new else W)/f'models/time12/{tag}.json')
 end=read((ex if new else W)/f'models/end14/{tag}.json')
 assert train['w']==base['weights'] and end['sphere']==base['read14']
 for name in ('f.f32','adj.u32','xyz.f32'):assert hd(out/s/name)==base[name.split('.')[0]]
 mask=read(out.parent/'with-mask'/s/'meta.json');assert mask['n']==n
 assert mask['codes']==hd(out.parent/'with-mask'/s/'codes.u16') and mask['W']==hd(out.parent/'with-mask'/s/'W.u8')
 fit=read(K/f'eval/learn/srisk8/{tag}.json')
 if new:
  meta=ref20[s];q=b20[s];assert q['sha']==meta['sha']==mask['packet'] and q['graphSha']==meta['graph']
  assert base['f']==meta['features']==q['fSha'] and base['xyz']==meta['xyz'] and base['adj']==meta['adj']
  assert mask['W']==meta['W'] and mask['codes']==meta['idx']
  proof=read(O/f'gsn-v35/metrics/lift/{s}.json')['views']
 else:
  p=s+'-sam2-syn';meta=ref8[p];q=b8[p];assert q['sha']==meta['sha']==mask['packet']
  assert mask['W']==meta['sourceW']==q['sourceW'] and mask['codes']==meta['sourceIx']==q['sourceIx']
  h=read(O/f'gsn-v34/origin14/exact/proof/{s}.json')['hashes']
  assert base['xyz']==h['xyz'] and base['f']==h['feature'] and base['adj']==h['adj']
  assert sha(np.array(base['weights'],'<f8'))==h['t'] and sha(np.array(base['read14'],'<f8'))==h['end']
  assert mask['W']==h['W'] and mask['codes']==h['codes']
  proof=read(O/f'gsn-v9/models/general9/local/{tag}.json')['frames']
 z=np.memmap(Q/s/'sam2.ply',mode='r',dtype='<f4',offset=fmeta['header'],shape=(n,110))
 x=z[:,:3].copy();f=z[:,61:93].copy();c=np.clip(.5+.2820948*z[:,6:9],0.,1.)
 assert sha(x)==train['xyz_sha'] and sha(f)==train['feature_sha']==fmeta['feature_sha'] and sha(z[:,:61])==fmeta['geometry_sha']
 f32=np.fromfile(out/s/'f.f32','<f4').reshape(n,32)
 x32=np.fromfile(out/s/'xyz.f32','<f4').reshape(n,3)
 a=np.linalg.norm(f,axis=1)>.5;b=np.linalg.norm(f32,axis=1)>.5
 similarity=np.einsum('ij,ij->i',f[a&b],f32[a&b])
 r=read(labels/f'{s}.json');cfg=read(O/f'spikive-v33/learn/models/{s}.json');v=cfg['source']
 assert sha(x)==v['xyz'] and v.get('obs',v.get('grid'))==r['grid'] and r['token']==v['token']
 assert [ (k['view'],k['rgb'])for k in proof ]==[(k['view'],k['rgb'])for k in plan[s]]
 with np.load(K/f'eval/rays/{s}.npz')as z:xy=z['xy'];peak=z['peak'];views=z['views'].tolist()
 assert views==[q['view']for q in proof] and peak.shape==(15,n)
 cp=K/f'eval/rays/{s}.npz' if new else O/f'gsn-v26/raw/optics/map/{tag}.npz'
 assert hd(cp)==r['address']
 with np.load(cp)as a2:xy2=a2['xy'];peak2=a2['peak'];assert views==a2['views'].tolist()
 p=peak>0;u=peak2>0;joint=u&p
 delta=np.linalg.norm(xy[joint].astype('f8')-xy2[joint],axis=1)
 d=D/f'spikive-v33m/labels/{s}.npz';assert hd(d)==r['labels']
 with np.load(d)as m:
  assert m['views'].tolist()==views and m['seeds'].tolist()==[k['seed'] for k in cfg['trace']['starts']]
  assert m['den'].shape==(32,n) and m['yes'].shape==(32,4,n)
  ok=np.array([k['allow'] for k in plan[s]])
  assert np.array_equal((u[ok][:,m['seeds']].astype('u1').T@u[ok].astype('u1')),m['den'])
  assert (m['yes'][:,3,:]<=m['den']).all()
 res=dict(scene=s,core=int(not new),n=n,native_xyz=sha(x),native_f=sha(f),web_xyz=base['xyz'],web_f=base['f'],adj=base['adj'],mean_similarity=float(np.mean(similarity)),p01_similarity=float(np.percentile(similarity,1)),maximum_xyz=float(np.max(abs(x-x32))),valid_native=int(a.sum()),valid_web=int(b.sum()),valid_xor=int((a^b).sum()),same_order=True,same_15rgb=True,mask_eligible=len(r['photos']),prompts=r['prompts'],co_visible=int(joint.sum()),visibility_xor=int((u^p).sum()),xy_shifted=int((delta>0).sum()),xy_median=float(np.median(delta)),xy_p95=float(np.percentile(delta,95)),scratch_same_W=mask['W']==fit['W'],scratch_same_addr=mask['codes']==fit['idx'])
 res.update(heat(K,s,x,f,c,peak));res.update(spatial(K,s,n,xy,peak,views))
 return res
if __name__=='__main__':
 rows=[]
 for s in sys.argv[1:] or sorted(plan):
  v=scene(s);rows.append(v);print(s,v['heat_err'],v['valid_xor'],v['xy_p95'],v['scratch_same_W'],flush=True)
 if len(rows)==28:
  with (here/'audit.csv').open('w')as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
