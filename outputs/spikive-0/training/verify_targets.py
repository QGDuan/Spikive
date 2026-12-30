"""CPU aggregation from raw official packed mask outputs, separate from predictions. No test masks."""
from targets import *
def lines(p):
 with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def verify(s):
 extra=s.startswith('d_');folder=out/s;target=read(folder/'target.json')
 assert hd(folder/'target.npz')==target['sha']
 cfg,seeds,plan,xy,valid=source(s)
 assert target['weights']=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
 assert target['code']==hd(here/'targets.py') and target['plan']==hd(M/'plan.json')
 with np.load(folder/'target.npz',allow_pickle=False)as z:
  assert set(z.files)=={'yes','den','seeds'} and np.array_equal(z['seeds'],seeds)
  yes=z['yes'];den=z['den']
 with np.load(original/f'{s}.npz',allow_pickle=False)as zz:
  oldy=zz['yes'][:,3];oldden=zz['den'];old_order=zz['order'];old_rank=zz['rank']
  assert np.array_equal(zz['seeds'],seeds)
 oldmeta=read(M/f'{s}.json')
 a=np.zeros_like(yes);b=np.zeros_like(den)
 old_items={(int(r['slot']),int(r['source_index'])):r for r in lines(M/f'{s}.csv')}
 table=old_items if extra else {(int(r['slot']),int(r['source_index'])):r for r in lines(folder/'aligned.csv')}
 prior={k['view']:k for k in oldmeta['photos']}
 n=0;hits=0;moved=0;checks=0
 for k,c in enumerate(plan):
  v=c['view'];w,h=c['size']
  if not c['allow']:
   assert v not in prior;continue
  f=original/f'obs/{s}/{v}.npz' if extra else folder/f'aligned/{v}.npz'
  if extra:assert hd(f)==prior[v]['sha']
  with np.load(f,allow_pickle=False)as z:
   rows=z['rows'];bits=z['masks']
   assert np.array_equal(rows,np.flatnonzero(valid[k,seeds]))
   assert z['size'].tolist()==[w,h]
   if not extra:tokens=z['token']
  j=np.flatnonzero(valid[k]);u,yy=xy[k,j].astype('i8').T
  assert (u<w).all()and (yy<h).all()
  px=yy*w+u
  for l,i in enumerate(rows):
   r=table[(k,i)];seed=seeds[i];src=xy[k,seed].tolist()
   assert src==[int(r['x']),int(r['y'])] and int(r['seed'])==seed and int(r['view'])==v
   if (k,i)in old_items:
    t=old_items[k,i];checks+=1;moved+=src!=[int(t['x']),int(t['y'])]
   if extra:
    idx=int(old_order[i,k,old_rank[i,k]]);assert idx==int(r['token'])
    assert float(r['score_3'])==max(float(r['score_'+str(c)]) for c in range(3))
    m=bits[l,idx];assert sha(bits[l])==r['packed'];hit=int(r['hit_3'])
   else:
    idx=int(np.argmax([float(r['s'+str(c)])for c in range(3)]))
    assert idx==int(tokens[l])==int(r['winner'])
    m=bits[l];assert sha(m)==r['packed'];hit=int(r['hit'])
   view=np.unpackbits(m,count=w*h)
   assert int(view[src[1]*w+src[0]])==hit
   a[i,j]+=view[px];b[i,j]+=1;hits+=hit;n+=1
 assert n==len(table)==target['calls'] and hits==target['hits']
 assert np.array_equal(a,yes) and np.array_equal(b,den)
 both=(oldden>0)&(den>0)
 switched=int(((2*oldy>=oldden)!=(2*yes>=den))[both].sum())
 disagree=int(np.count_nonzero((oldy*den-yes*oldden)[both]))
 return dict(scene=s,n=cfg['n'],sources=len(seeds),calls=n,recomputed=target['new_calls'],eligible=target['frames'],hits=hits,cells=den.size,observed=int((den>0).sum()),blank=target['blind_seeds'],both_calls=checks,moved_calls=moved,both_pairs=int(both.sum()),fraction_changed=disagree,majority_changed=switched,unknown_changed=int(((oldden==0)!=(den==0)).sum()),peak_MiB=target['MiB'],sha=target['sha'])
def main():
 scenes=sorted(read(M/'plan.json')['scenes'],key=lambda s:(not s.startswith('d_'),s));rows=[]
 for s in scenes:
  t=out/s/'target.json'
  deadline=time.monotonic()+150
  while not t.exists() and time.monotonic()<deadline:time.sleep(.5)
  v=verify(s);rows.append(v);print(s,v['calls'],v['moved_calls'],v['fraction_changed'],v['majority_changed'],flush=True)
 assert len(rows)==28 and sum(a['eligible']for a in rows)==402
 with (here/'targets.csv').open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
