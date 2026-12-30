"""Read-only post-prediction evaluation. Match archived W14 masks and sample the same cameras for every arm."""
from paired_eval import *
import zlib
R=H/'w14'
PREFIX='lift_' if '--lift'in sys.argv else ''
O=H.parent
@torch.inference_mode()
def score(tag):
 path=R/(PREFIX+'trial')/tag;dst=R/(PREFIX+'scores')/(tag+'.csv')
 if dst.exists():return
 meta=read(path/'done.json');s=tag[2:];n=meta['n']
 keys=meta['marks'];seen={};joints={}
 for k,entry in keys.items():
  raw=(path/(k+'.z')).read_bytes();assert sha(raw)==entry['hash']
  joints[k]=np.frombuffer(zlib.decompress(raw),dtype='u1').reshape(len(meta['items']),-1)
 src=H/'qa/surface/clicks'/tag
 with np.load(src/'pred.npz')as before:
  for i,r in enumerate(meta['items']):
   panel,q=r['panel'],r['q'];seen[panel,q]=i
   if panel=='legacy':
    with np.load(X/'pred/v34'/s/'masks.npz')as f:base=f['W14_'+str(q)]
   else:base=before[f'{panel}_W14_{q}_repick']
   assert np.array_equal(base,joints['base'][i]),(s,panel,q)
 b=directory(s,'surface');m=op.Scene(b/'sam2.ply');assert n==m.n
 records=defaultdict(list);gc={}
 for r in rows(H/'metrics/surface'/(tag+'.csv')):
  if r['method']!='W14':continue
  p=r['panel'];v=int(r['view'])
  if p not in gc:gc[p]={e['view']:e for e in read(O/f'gsn-v29/{p}/judge/cameras.json')[tag]}
  records[p,v].append(r)
 if s in names:
  cam=get(s)
  for r in rows(X/'v34'/s/'seg.csv'):
   if r['method']=='W14'and r['registered']=='True' and s!='scan24':records['legacy',int(r['view'])].append(r)
 result=[]
 with np.load(J/'references/selected.npz')as masks:
  for (p,v),block in records.items():
   if p=='legacy':
    c=cam[v]['new'];common,warp=grid(cam[v])
   else:
    c=gc[p][v];common=True;warp=lambda x:x
   w,h=c['size'];gen=raster.GaussianRasterizer(raster_settings=rs(c))
   bits=lambda x:np.unpackbits(x,count=w*h).reshape(h,w).astype(bool)
   for r in block:
    q=int(r['q']);i=seen[p,q];truth=r.get('ref',r.get('ref_sha'));ref=bits(masks[truth])&common
    kk=list(keys)
    for a0 in range(0,len(kk),3):
     ids=kk[a0:a0+3];object_mask=np.stack([np.unpackbits(joints[k][i],count=n)for k in ids],1)
     y,_,aux=gen(means3D=m.xyz,means2D=m.dummy,colors_precomp=F.pad(tensor(object_mask),(0,3-len(ids))),opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=F.normalize(m.quat,dim=1))
     output=from_tensor(warp(y)>=.5)
     for k,cur in zip(ids,output):
      cur=cur&common;tp=int((cur&ref).sum());fp=int(cur.sum())-tp;fn=int(ref.sum())-tp
      if k=='base':
       assert sha(np.packbits(cur))==r.get('new_sha',r.get('repick_mask')),(tag,p,q,v,'render')
      z=keys[k]['stats'][i];e=meta['items'][i]
      result.append(dict(scene=s,panel=p,q=q,name=r['name'],source=int(r['source']),src=r['src'],view=v,arm=k,seed=z['id'],hit=e['hit'],n=z['count'],ms=z.get('ms',0),same=z.get('same',0),cross=z.get('cross',0),touched=z.get('touched',0),terminal=z.get('terminal',0),forced=z['force'],
             iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),tp=tp,fp=fp,fn=fn,area=int(ref.sum())/(w*h)))
 scores(dst,result);print(tag,len(result),'verified',flush=True)
if __name__=='__main__':
 O=H.parent
 settings();torch.cuda.set_per_process_memory_fraction(.16)
 todo=['d_'+s for s in sources]
 while todo:
  for t in todo.copy():
   if not(R/(PREFIX+'trial')/t/'done.json').exists():continue
   score(t);torch.cuda.empty_cache();todo.remove(t)
  if todo:time.sleep(4)
