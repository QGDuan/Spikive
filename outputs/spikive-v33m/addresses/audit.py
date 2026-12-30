"""Read-only diagnostics on V33's real address and prefix tables. CPU-only. No reference or evaluation data."""
import sys, pathlib
BASE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'labels'))
from common import *
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
def deny(event,args):
 if event=='open' and isinstance(args[0],str) and any(x in args[0].lower()for x in ('/judge/','/timejudge/','/references/','/held_image','/predictions/','/masked-main/','/gsn-v14/','/stim/','/tests/')):
  raise PermissionError(args[0])
sys.addaudithook(deny)
plan=read(M/'plan.json')['scenes']
def addresses(s,vs):
 # Preserve V33's historical floating-point operation order exactly.
 with np.load(address(s))as z:
  xy=z['xy'];ok=z['peak']>0;assert np.array_equal(z['views'],vs)
 obs=np.full((ok.shape[1],15),-1,np.int32)
 for v,c in enumerate(plan[s]):
  raw=xy[v,ok[v]].astype('f8')+.5;size=np.array(c['size'])
  u,j=np.floor(raw*(64/size) if s.startswith('d_') else raw*64/size).astype('i4').T
  assert min(u.min(),j.min())>=0 and max(u.max(),j.max())<64
  obs[ok[v],v]=v*4096+j*64+u
 return xy,obs
def groups(key):
 keys=np.ascontiguousarray(key)
 assert keys.ndim==2
 rows=keys.view(f'V{keys.shape[1]*keys.itemsize}').reshape(-1)
 return np.unique(rows,return_inverse=True,return_counts=True)[1:]
def entropy(f):
 a=np.clip(f,0.,1.)
 return -(a*np.log2(a.clip(1.e-16))+(1-a)*np.log2((1-a).clip(1.e-16)))
def hist(s,mode,key,p,n):
 # One output bit per equivalence class. Store the sufficient statistics for exact pooled maxima.
 g,counts=groups(key)
 fg=np.bincount(g,p).astype('i8');den=np.bincount(g,n).astype('i8');bg=den-fg
 mixed=(fg>0)&(bg>0)
 assert np.all(den>0) and np.all(bg>=0)
 # A class may have conflicting votes on one row, or incompatible per-row majority labels.
 pos=np.bincount(g,2*p>n);neg=np.bincount(g,2*p<n)
 flip=(pos>0)&(neg>0)
 h=dict(scene=s,mode=mode,rows=len(p),classes=len(fg),reused=int((counts*(counts>1)).sum()),classes_reused=int((counts>1).sum()),max_class=int(counts.max()),
        mixed=int(mixed.sum()),mixed_rows=int(counts[mixed].sum()),opposite=int(flip.sum()),opposite_rows=int(counts[flip].sum()),positive=int(p.sum()),votes=int(n.sum()),
        errors=int(np.minimum(fg,bg).sum()),absolute_error=int(np.minimum(p,n-p).sum()))
 f=p/n
 group_mean=np.bincount(g,f)/counts
 h['entropy_sum']=float((den*entropy(fg/den)).sum())
 h['row_bits_sum']=float((counts*entropy(group_mean)).sum())
 h['irreducible_mse_sum']=float(np.square(f-group_mean[g]).sum())
 h['soft_flip_rows']=int(counts[(np.bincount(g,f*f)/counts-group_mean**2)>1e-10].sum())
 h['singleton']=int((counts==1).sum())
 assert h['errors']>=h['absolute_error']
 return h,(fg,bg)
def auc_score(x,y):
 # AUC counted by tie groups. A tied foreground/background pair contributes 0.5.
 idx=np.argsort(x,kind='stable');u=x[idx];labels=y[idx].astype('i8')
 cuts=np.r_[0,np.flatnonzero(np.diff(u))+1]
 nf=np.add.reduceat(labels,cuts);nb=np.diff(np.r_[cuts,len(x)])-nf
 return float((nf*(np.cumsum(nb)-.5*nb)).sum()/(nf.sum()*nb.sum()))
def segment(s,tag,mask,num,den):
 y=num[mask];d=den[mask]
 return dict(scene=s,tag=tag,rows=int(mask.sum()),known=int((d>0).sum()),votes=int(d.sum()),positive=int(y.sum()),negative=int((d-y).sum()),mixed=int(((y>0)&(y<d)).sum()),
             all_negative=int(((y==0)&(d>0)).sum()),all_positive=int(((y==d)&(d>0)).sum()),majority_negative=int((2*y<d).sum()),tie=int(((2*y==d)&(d>0)).sum()))
def process(s):
 orig=read(T/f'learn/models/{s}.json');meta=read(M/f'{s}.json')
 assert hd(address(s))==meta['address'] and hd(L/f'{s}.npz')==meta['labels']
 qpath=L.parent/f'prefix/{s}.npz';assert hd(qpath)==read(BASE.parent/f'qa/reproduce/{s}.json')['digest']
 with np.load(qpath) as z:
  row=z['source_index'];dst=z['idx'];x=z['x'];cross=z['cross'];rep=z['rep_count']
  local=np.stack((x,cross,z['debt'],z['near'],z['surface'].clip(max=0)),axis=1)
  t0=z['clock']
 assert len(set(zip(row,dst)))==len(row)
 with np.load(L/f'{s}.npz')as z:
  seeds=z['seeds'];views=z['views'];yes=z['yes'][row,3,dst];den=z['den'][row,dst]
  rank=z['rank'];order=z['order']
 assert seeds.tolist()==[a['seed']for a in orig['trace']['starts']] and np.all(seeds[row]!=dst)
 xy,obs=addresses(s,views)
 assert sha(obs)==meta['grid']==orig['source'].get('grid',orig['source'].get('obs'))
 src=seeds[row];a=obs[src];b=obs[dst];del obs
 valid=den>0;common=(a>=0)&(b>=0);eq=common&(a==b)
 split=(np.array([a['group']for a in orig['trace']['starts']])[row,None]&(1<<np.arange(15)))>0
 c=common.sum(1);match=eq.sum(1)
 known=common&np.array([a['allow']for a in plan[s]])
 assert np.array_equal(known.sum(1),den)
 assert np.array_equal((common&split).sum(1),rep)
 same=(a==b).all(1)&(c>0)
 strata=[segment(s,k,g,yes,den) for k,g in [
  ('all',c>=0),('none',c==0),('distinct', (match==0)&(c>0)),('partial',(match>0)&(match<c)),('all_common',(c>0)&(match==c)),
  ('all_common_2plus',(c>=2)&(match==c)),('same_signature',same),('same_active',(rep>0)&((eq&split).sum(1)==rep)),
  ('any',match>0),('single_common',c==1),('one_tick',t0==1),('later',t0>1)]]
 spec=[];auc=[];labels=[];signatures=[];witness=[];vectors=hashlib.sha256();bboxes=[]
 viewvotes=np.zeros_like(a,dtype='u1');cum=defaultdict(int)
 for v,m in enumerate(plan[s]):
  view=m['view'];w,h=m['size']
  raw=D/'gsn-v35/free'/('extra'if s.startswith('d_') else '')/f'layers/{s}/V43_{view}.npy'
  ft=np.load(raw).reshape(4096,576);assert ft.dtype==np.float32 and np.isfinite(ft).all()
  vectors.update(ft)
  # Check numeric identity without lossy hashing. Canonicalize signed zero.
  ft[ft==0.]=0.
  unique=np.unique(ft.view('V2304').ravel()).size;assert unique==4096,(s,v,unique)
  # Effective rank is defined by the second spectral moment, not by estimating class count.
  centered=ft-ft.mean(0,keepdims=True);cov=centered.T@centered;trace=np.trace(cov,dtype='f8')
  er=trace**2/np.square(cov,dtype='f8').sum()
  spec.append(dict(scene=s,slot=v,view=view,allowed=int(m['allow']),unique=int(unique),effective=float(er)))
  if not m['allow']:continue
  rec=next(p for p in meta['photos']if p['view']==view)
  obsfile=L/f'obs/{s}/{view}.npz';assert hd(obsfile)==rec['sha']
  with np.load(obsfile)as z:rs=z['rows'];packed=z['masks']
  for i,r in enumerate(rs):
   sel=np.flatnonzero((row==r)&known[:,v])
   if not len(sel):continue
   token=order[r,v,rank[r,v]]
   pos=xy[v,dst[sel]].astype('i8');g=pos[:,1]*w+pos[:,0]
   response=((packed[i,token][g>>3]>>(7-(g&7)))&1).astype('i4')
   viewvotes[sel,v]=response
   u=b[sel,v]%4096;q=a[sel[0],v]%4096
   assert (q==u).tolist()==eq[sel,v].tolist()
   sx,sy=map(int,xy[v,int(seeds[r])]);sourcehit=int((packed[i,token,(sy*w+sx)//8]>>(7-(sy*w+sx)%8))&1)
   alias_here=(u==q);pix=(g==sy*w+sx)
   assert np.all(~pix|alias_here) and np.all(response[pix]==sourcehit)
   for name,flag in [('same',alias_here),('same_pixel',pix),('same_other',alias_here&~pix),('distinct',~alias_here)]:
    cum[name]+=int(flag.sum());cum[name+'_negative']+=int((1-response[flag]).sum())
    cum[name+'_src_positive_receiver_negative']+=int((1-response[flag]).sum())*sourcehit
    cum[name+'_src_negative_receiver_positive']+=int(response[flag].sum())*(1-sourcehit)
   # Key includes seed AND camera. Decisions for unrelated prompts can never conflict.
   key=int(r)*15+v
   signatures.append(np.stack([np.full(len(u),key),u,g],axis=1))
   labels.append(response)
   # Witness: equal frozen vectors for two receivers under one positive prompt, different output.
   if len(witness)<4:
    posids=np.flatnonzero(response==1);negids=np.flatnonzero(response==0)
    both=np.intersect1d(u[posids],u[negids])
    if len(both):
     tok=q if q in both else int(both[0])
     pp=posids[(u[posids]==tok).nonzero()[0][0]];nn=negids[(u[negids]==tok).nonzero()[0][0]]
     witness.append(dict(scene=s,source_index=int(r),seed=int(seeds[r]),view=view,sx=sx,sy=sy,source_token=int(q),token=int(tok),in_id=int(dst[sel[pp]]),in_x=int(pos[pp,0]),in_y=int(pos[pp,1]),out_id=int(dst[sel[nn]]),out_x=int(pos[nn,0]),out_y=int(pos[nn,1]),same_dimensions=576,other_common_diff=int(((b[sel[pp]]>=0)&(b[sel[nn]]>=0)&(b[sel[pp]]!=b[sel[nn]])).sum())))
   if np.any(response) and not np.all(response):
    mat=ft[np.unique(np.r_[u,q])]
    ids=np.searchsorted(np.unique(np.r_[u,q]),np.r_[u,q]);vec=mat.astype('f8')
    vq=vec[ids[-1]]
    dd=vec@vq;cos=dd/np.maximum(1.e-12,np.linalg.norm(vq)*np.linalg.norm(vec,axis=1))
    sq=-np.square(vec-vq).sum(1)
    stats={k:auc_score(z[ids[:-1]],response)for k,z in [('rawdot',dd),('cosine',cos),('negdist',sq)]}
    auc.append(dict(scene=s,view=view,source=int(r),votes=len(response),positives=int(response.sum()),**stats,same=auc_score(alias_here.astype('i4'),response),split_current=auc_score(x[sel],response)))
 assert np.array_equal(viewvotes.sum(1),yes)
 assert vectors.hexdigest()==meta['token']==orig['source']['token']
 vv=np.concatenate(signatures);yy=np.concatenate(labels).astype('i8')
 assert int(den.sum())==len(yy)
 shared=np.where(common,b,-1)
 modes=[]
 def add(k,arr):modes.append(hist(s,k,np.column_stack((row,arr))[valid],yes[valid],den[valid]))
 # Methods consume the same supervised rows except per-angle upper bounds which partition votes.
 for k,col in [('view_pixel',2),('view_token',1)]:
  modes.append(hist(s,k,vv[:,[0,col]],yy,np.ones_like(yy)))
 add('seed_only',row);add('common15',shared);add('all15',b)
 add('split_common',np.where(split,shared,-1))
 add('split_all',np.where(split,b,-1))
 add('x',x);add('x_cross',np.stack((x,cross),axis=1));add('local',local)
 add('id',dst)
 out=dict(scene=s,covisible=int(c.sum()),same_all=int(match.sum()),used=int(den.sum()),**cum)
 print('PASS',s,len(row),len(yy),int((match>0).sum()),len(auc),flush=True)
 return out,strata,modes,spec,auc,witness
def aggregate(rows,keys):
 out=[]
 for k in sorted(set(r[keys]for r in rows)):
  part=[r for r in rows if r[keys]==k]
  out.append({keys:k,**{f:sum(r[f]for r in part)for f in part[0]if f not in (keys,'scene')}})
 return out
def main():
 with ProcessPoolExecutor(4)as pool:records=list(pool.map(process,sys.argv[1:]or list(plan)))
 if len(records)!=28:return
 per=[r[0]for r in records];writecsv('views.csv',per)
 strata,modes,spec,aucs,wit=[[v for r in records for v in r[j]] for j in range(1,6)]
 writecsv('scene_strata.csv',strata);writecsv('strata.csv',aggregate(strata,'tag'))
 writecsv('spectra.csv',spec);writecsv('rankings.csv',aucs);writecsv('witnesses.csv',wit)
 writecsv('scene_bounds.csv',[m[0]for m in modes])
 bounds=aggregate([m[0]for m in modes],'mode')
 for row in bounds:
  k=row['mode'];fg,bg=[np.concatenate([p[j]for m,p in modes if m['mode']==k])for j in [0,1]]
  # Sort by class purity. An exact maximizing set includes the next class iff foreground/background > current IoU.
  idx=np.argsort(-(fg/(fg+bg)),kind='stable')
  curve=np.cumsum(fg[idx])/(fg.sum()+np.cumsum(bg[idx]))
  row['max_class']=max(m[0]['max_class']for m in modes if m[0]['mode']==k)
  row['acc']=1-row['errors']/row['votes'];row['iou']=float(curve.max())
  row['bits_per_vote']=row['entropy_sum']/row['votes']
  row['bits_per_row']=row['row_bits_sum']/row['rows']
  row['irreducible_mse']=row['irreducible_mse_sum']/row['rows']
  assert fg.sum()==row['positive'] and fg.sum()+bg.sum()==row['votes']
  assert abs(float((fg-row['iou']*bg).clip(min=0).sum()-row['iou']*fg.sum()))<1e-6
 writecsv('bounds.csv',bounds)
 avg={k:sum(r[k]for r in per)for k in per[0]if k!='scene'}
 avg['cameras']=len(spec);avg['mean_effective_rank']=float(np.mean([a['effective']for a in spec]));avg['auc_samples']=len(aucs)
 avg['auc']={k:float(np.mean([a[k]for a in aucs])) for k in ('rawdot','cosine','negdist','same','split_current')}
 write('summary.json',avg);print(avg)
if __name__=='__main__':main()
