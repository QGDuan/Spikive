"""Verify SAM2 prompt masks, replay all projected votes and measure grid-prompt mismatch.
No training. The nearest-grid diagnostic uses no predicted GSN labels or held-out images.
"""
from inputs import *
def sample_rows(bits,ix,u,v):
 """Rowwise lookup. bits: [prompts,h,ceil(w/8)], u and v: integer mask pixel positions."""
 return (bits[ix,v,u>>3]>>(7-(u&7)))&1
def pack_rows(bits,ix,pix):
 """Rowwise lookup. bits are packed across the full unpadded image."""
 return (bits[ix,pix>>3]>>(7-(pix&7)))&1
def positive_projection(s,v,k,c,item,xx,good,seeds,tbl,extra,truth):
 W,H=c['size'];hh,ww=[int(x*1024/max(H,W)+.5)for x in (H,W)]
 gy,gx=np.arange(16,hh,32),np.arange(16,ww,32)
 grid=np.stack(np.meshgrid(gx,gy),axis=-1).reshape(-1,2)
 path=root(s)/f'stim/sam2/{s}/{v}.npz'
 with np.load(path,allow_pickle=False)as z:
  assert set(z.files)=={'xy','shape','signal','quality','w','encoder','rgb'}
  raw=z['signal'];q=z['quality'];xy=z['xy'];w=int(z['w']);h=raw.shape[1]
  assert z['shape'].tolist()==[H,W] and str(z['rgb'])==c['rgb']
  assert (h,w)==(round(hh/4),round(ww/4)) and np.array_equal(grid,4*xy)
  assert q.shape==(len(grid),)and np.isfinite(q).all()and raw.dtype==np.uint8
  assert raw.shape==(len(grid),h,(w+7)//8)
  if extra:
   assert item['view']==v and item['rgb']==str(z['rgb']) and item['size']==c['size']
   assert item['signals']==sha(raw)and int(item['prompts'])==len(q)
  else:
   assert (item['raw'],item['encoder'],int(item['n']),item['matched_sig'])==(
    str(z['rgb']),str(z['encoder']),len(q),sha(raw))
 assert w%8==0 or (raw[:,:,-1]&((1<<(8-w%8))-1)==0).all()
 # Same coordinate convention as W14 direct peak projection, no learned regions or addresses.
 visible=np.flatnonzero(good);x,y=xx[visible].astype(np.int64).T
 assert x.min()>=0 and y.min()>=0 and x.max()<W and y.max()<H
 u=((2*x+1)*w)//(2*W);vrow=((2*y+1)*h)//(2*H);flat=y*W+x
 nper=np.bincount(u+w*vrow,minlength=h*w)
 gx0,gy0=xy.astype('i8').T
 gx0=gx0.clip(0,w-1);gy0=gy0.clip(0,h-1)
 own=sample_rows(raw,np.arange(len(q)),gx0,gy0)
 samecell=nper[gx0+w*gy0]
 srcslots=np.flatnonzero(good[seeds])
 sources=seeds[srcslots]
 # top of three from the original *positive physical prompt*, never chosen using a grid mask.
 maskfile=(L/f'obs/{s}/{v}.npz')if extra else(E/f'with-mask/{s}/aligned/{v}.npz')
 with np.load(maskfile,allow_pickle=False)as z:
  assert np.array_equal(z['rows'],srcslots)and z['size'].tolist()==[W,H]
  bits=z['masks']
 masks=[];hits=[]
 for ll,i in enumerate(srcslots):
  row=tbl[k,i]
  assert int(row['view'])==v and int(row['seed'])==seeds[i]
  assert xx[seeds[i]].tolist()==[int(row['x']),int(row['y'])]
  assert sha(bits[ll])==row['packed']
  if extra:
   assert float(row['score_3'])==max(float(row['score_'+str(i)])for i in range(3))
   chosen=bits[ll,int(row['token'])];hit=int(row['hit_3'])
  else:
   assert int(row['winner'])==int(np.argmax([float(row['s'+str(i)])for i in range(3)]))
   chosen=bits[ll];hit=int(row['hit'])
  unpack=np.unpackbits(chosen,count=W*H)
  assert unpack[int(row['y'])*W+int(row['x'])]==hit
  truth[i,visible]+=unpack[flat]
  masks.append(chosen);hits.append(hit)
 rows=0;nearhit=0;coarse=0;exact=0;sampled=0;iou_sum=0.;empty_union=0;multi=0
 if len(srcslots):
  a,b=xx[sources].astype('i8').T
  nj=np.abs(a[:,None]*ww-gx[None,:]*W).argmin(1)
  nk=np.abs(b[:,None]*hh-gy[None,:]*H).argmin(1)
  nearest=nk*len(gx)+nj
  assert np.array_equal(grid[nearest].T,np.stack([gx[nj],gy[nk]]))
  us=((2*a+1)*w)//(2*W);vs=((2*b+1)*h)//(2*H)
  exact=int(np.count_nonzero((a*ww==gx[nj]*W)&(b*hh==gy[nk]*H)))
  same=(us==gx0[nearest])&(vs==gy0[nearest])
  coarse=int(same.sum());multi=int((same&(samecell[nearest]>1)).sum())
  nearhit=int(sample_rows(raw,nearest,us,vs).sum())
  # Same physical sample for every prompt in this view. This is a diagnostic, never a benchmark.
  sz=min(4096,len(visible));ix=np.random.default_rng(130109+k).choice(len(visible),sz,replace=False)
  q_orig=pack_rows(np.stack(masks),np.arange(len(masks))[:,None],flat[ix][None,:])
  q_grid=sample_rows(raw,nearest[:,None],u[ix][None,:],vrow[ix][None,:])
  unions=np.bitwise_or(q_grid,q_orig).sum(1);inter=np.bitwise_and(q_grid,q_orig).sum(1)
  ok=unions>0
  sampled=int(ok.sum());empty_union=len(ok)-sampled
  iou_sum=float((inter[ok]/unions[ok]).sum())
  rows=len(masks)*sz
 return dict(scene=s,slot=k,view=v,W=W,H=H,w=w,h=h,physical_visible=len(visible),
             nonempty_projection_pixels=int((nper>0).sum()),grid=len(q),prompt_in_own_grid_mask=int(own.sum()),
             grid_cell_peak_count_zero=int((samecell==0).sum()),grid_cell_peak_count_one=int((samecell==1).sum()),
             grid_cell_peak_count_multi=int((samecell>1).sum()),grid_positive_cell_with_peak=int(((own==1)&(samecell>0)).sum()),
             blank_masks=int((raw.max((1,2))==0).sum()),quality_min=float(q.min()),quality_max=float(q.max()),
             physical_prompts=len(srcslots),physical_hits=sum(hits),same_pixel_exact=exact,
             same_cell=coarse,multi_if_same=multi,nearest_hits=nearhit,diag_sampled_pairs=rows,
             diag_prompt_count=sampled,diag_prompt_empty=empty_union,diag_sum_iou=iou_sum,signal_sha=sha(raw),stim_sha=digest(path))
def audit(s):
 extra=s.startswith('d_');path=E/f'with-mask/{s}/target.npz'
 assert digest(path)==ref[s]['target']
 with np.load(path,allow_pickle=False)as z:
  seeds=z['seeds'];yes=z['yes'];den=z['den']
 truth=np.zeros_like(yes);out=[]
 cfg=read(P/f'inputs/{s}.json')
 assert digest(rays(s))==cfg['rays']
 with np.load(rays(s),allow_pickle=False)as z:
  xy=z['xy'];views=z['views'].tolist();visible=z['peak']>0
 assert views==[c['view']for c in plan[s]]
 if extra:items={c['view']:c for c in read(root(s)/f'input/{s}.json')['views']}
 ledger=(M/f'{s}.csv' if extra else E/f'with-mask/{s}/aligned.csv')
 tbl={(int(r['slot']),int(r['source_index'])):r for r in table(ledger)}
 for k,c in enumerate(plan[s]):
  if not c['allow']:continue
  v=c['view']
  row=positive_projection(s,v,k,c,items[v]if extra else core[s,v],xy[k],visible[k],seeds,tbl,extra,truth)
  out.append(row)
 assert np.array_equal(truth,yes)
 assert sum(r['physical_prompts']for r in out)==len(tbl)==int(ref[s]['prompts'])
 assert sum(r['physical_hits']for r in out)==int(ref[s]['hits'])
 return out
if __name__=='__main__':
 ref={r['scene']:r for r in table(A/'inputs.csv')}
 core={(r['scene'],int(r['camera'])):r for r in table(O/'gsn-v12/metrics/training_views.csv')if r['teacher']=='sam2'}
 assert len(core)==120
 rows=[]
 for s in sorted(plan):
  part=audit(s);print(s,len(part),sum(r['grid']for r in part),flush=True)
  rows.extend(part)
 assert len(rows)==402
 total={k:sum(r[k]for r in rows)for k,v in rows[0].items()if isinstance(v,(int,float))and k not in ('view','slot','W','H','w','h','quality_min','quality_max')}
 total.update(quality_min=min(r['quality_min']for r in rows),quality_max=max(r['quality_max']for r in rows),scenes=28,views=len(rows))
 total['diag_prompt_macro_iou']=total['diag_sum_iou']/total['diag_prompt_count']
 save('grid.csv',rows);(A/'grid.json').write_text(json.dumps(total,indent=2)+'\n')
 print(total)
