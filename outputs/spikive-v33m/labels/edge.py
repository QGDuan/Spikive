"""Train-only supervision for V33 incoming synapses and release. No test prompts or predictions."""
from common import *
from concurrent.futures import ProcessPoolExecutor
PLAN=read('plan.json')['scenes']
ART=M/'edge';CACHE=L/'edge'
def deny(evt,args):
 if evt=='open' and isinstance(args[0],str) and any(s in args[0].lower() for s in ('/judge/','/timejudge/','/references/','/predictions/','/gsn-v14/','/stim/')):raise PermissionError(args[0])
def compute(s):
 sys.addaudithook(deny)
 t0=time.monotonic();dest=CACHE/f'{s}.npz';file=L.parent/f'edges/{s}.npz';info=M.parent/f'qa/edge/{s}.json'
 while not file.exists() or not info.exists():
  if time.monotonic()-t0>150.:raise FileNotFoundError(file)
  time.sleep(.3)
 meta=read(f'{s}.json');assert hd(file)==read(info)['sha']
 if dest.exists():
  rec=read(ART/f'{s}.json');assert rec['labels']==hd(dest) and rec['input']==hd(file) and rec['teacher']==meta['labels'] and rec['implementation']==hd(__file__)
  return rec
 assert hd(address(s))==meta['address'] and hd(L/f'{s}.npz')==meta['labels']
 with np.load(file)as z:pre,dst,row=z['pre'],z['dst'],z['row']
 with np.load(address(s))as z:xy,ok,views=z['xy'],z['peak']>0,z['views']
 with np.load(L/f'{s}.npz')as z:
  yes=z['yes'][row,3,pre];den=z['den'][row,pre];rank,order,seeds=z['rank'],z['order'],z['seeds']
  assert np.array_equal(z['views'],views)
 count=len(pre);assert dst.shape==(count,16) and pre.shape==row.shape==(count,) and np.all(yes<=den)
 assert pre.min()>=0 and dst.min()>=0 and max(pre.max(),dst.max())<ok.shape[1]
 unique,first,rev=np.unique(pre,return_index=True,return_inverse=True)
 assert np.array_equal(dst[first][rev],dst)
 all_ids,indices=np.unique(np.concatenate((unique[:,None],dst[first]),axis=1).ravel(),return_inverse=True)
 idx=indices.reshape(-1,17);a,b=idx[:,0:1],idx[:,1:]
 inter=np.zeros(b.shape,'u2');union=inter.copy()
 picks=np.random.default_rng(330101).choice(count,min(count,128),replace=False)
 check1=np.zeros((len(picks),16),'u2');check2=check1.copy()
 ryes=np.zeros(count,'u1');rden=ryes.copy()
 photos={a['view']:a for a in meta['photos']}
 for v,c in enumerate(PLAN[s]):
  if not c['allow']:continue
  view=c['view'];w,h=c['size'];source=L/f'obs/{s}/{view}.npz'
  assert hd(source)==photos[view]['sha']
  with np.load(source)as z:rs,packed=z['rows'],z['masks']
  assert len(rs)<=32 and np.array_equal(rs,np.flatnonzero(ok[v,seeds]))
  if not len(rs):continue
  selected=order[rs,v,rank[rs,v]]
  assert np.all((0<=selected)&(selected<3))
  votes=packed[np.arange(len(rs)),selected]
  pos=xy[v,all_ids].astype('i8');pix=pos[:,1]*w+pos[:,0];visible=ok[v,all_ids];pix[~visible]=0
  assert pix.min()>=0 and pix.max()<w*h
  # Each bit represents an independent question addressed to the teacher in a single camera.
  maskbits=((votes[:,pix>>3]>>(7-(pix&7)).astype('u1'))&1).astype('u1')
  word=np.zeros(len(all_ids),'u4')
  for r,flag in enumerate(maskbits):word|=flag.astype('u4')<<r
  shared=visible[a]&visible[b]
  left,right=word[a],word[b]
  inter+=np.bitwise_count(left&right)*shared
  union+=np.bitwise_count(left|right)*shared
  # Explicit independent lookup at the original 2D pixel for sample directions.
  dense=np.unpackbits(votes,axis=1,count=w*h)
  def project(ids):
   u=xy[v,ids].astype('i8');ij=u[...,0]+w*u[...,1];ij[~ok[v,ids]]=0
   return dense[:,ij]
  src,dg=pre[picks],dst[picks]
  shared_check=ok[v,src,None]&ok[v,dg]
  A=project(src)[:,:,None];B=project(dg)
  check1+=(A&B).sum(0).astype('u2')*shared_check
  check2+=(A|B).sum(0).astype('u2')*shared_check
  match=np.full(len(seeds),-1,'i4');match[rs]=np.arange(len(rs))
  valid=(match[row]>=0)&ok[v,pre];rden+=valid
  u=xy[v,pre[valid]].astype('i8');ryes[valid]+=dense[match[row[valid]],u[:,0]+w*u[:,1]]
 inter,union=inter[rev],union[rev]
 assert np.array_equal(check1,inter[picks]) and np.array_equal(check2,union[picks])
 assert np.array_equal(yes,ryes) and np.array_equal(den,rden)
 assert np.all(inter<=union) and union.max()<=meta['prompts']
 tmp=dest.with_suffix('.partial')
 with tmp.open('wb')as f:np.savez(f,inter=inter,union=union,yes=yes,den=den)
 rec=dict(scene=s,n=count,unique_pre=len(unique),directions=union.size,known=int((union>0).sum()),positive=int((inter>0).sum()),release=int((den>0).sum()),release_positive=int((yes>0).sum()),direction_checks=check1.size,release_checks=count,
          labels=hd(tmp),input=hd(file),teacher=meta['labels'],implementation=hd(__file__),seconds=time.monotonic()-t0)
 write(ART/f'{s}.json',rec);tmp.replace(dest)
 print(s,count,rec['known'],rec['release'],round(rec['seconds'],2),flush=True)
 return rec
if __name__=='__main__':
 ART.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
 names=sys.argv[1:]or ['d_kitchen']+[k for k in PLAN if k!='d_kitchen']
 with ProcessPoolExecutor(4)as pool:rows=list(pool.map(compute,names))
 if len(rows)==len(PLAN):
  total={k:sum(r[k]for r in rows)for k in ('n','unique_pre','directions','known','positive','release','release_positive','direction_checks','release_checks')}
  write('edge_summary.json',total);writecsv('edge.csv',rows);print(total,flush=True)
