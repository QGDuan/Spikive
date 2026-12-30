"""Tie-aware source-conditional foreground/background pair identification. No held-out labels."""
from audit import *
def check(s):
 p=L.parent/f'prefix/{s}.npz'
 with np.load(p)as z:
  dst=z['idx'];row=z['source_index'];x=z['x'];local=np.stack((x,z['cross'],z['near'],z['debt'],z['surface'].clip(max=0.)),axis=1)
 with np.load(L/f'{s}.npz')as z:
  y=z['yes'][row,3,dst].astype('i4');n=z['den'][row,dst].astype('i4');seeds=z['seeds'];views=z['views']
 xy,obs=addresses(s,views)
 assert sha(obs)==read(M/f'{s}.json')['grid']
 src=seeds[row];ia=obs[src];ib=obs[dst];common=(ia>=0)&(ib>=0)
 active=np.array([r['group']for r in read(T/f'learn/models/{s}.json')['trace']['starts']])[row,None]&(1<<np.arange(15))
 values=dict(all15=ib,common15=np.where(common,ib,-1),split_common=np.where(common&(active>0),ib,-1),x=x[:,None],local=local)
 agg=[];ranks=[]
 for r,seed in enumerate(seeds):
  # Keep strict majorities only. Ties and missing values both satisfy 2y=n.
  keep=(row==r)&(2*y!=n);g=(2*y>n)[keep].astype('i4');pos=int(g.sum());neg=len(g)-pos
  if not (pos and neg):continue
  denom=pos*neg
  aux=dict(scene=s,r=int(r),seed=int(seed),fg=pos,bg=neg,pairs=denom)
  raw=auc_score(x[keep],g)
  delta=x[keep][g==1,None]-x[keep][g==0][None,:]
  assert abs(raw-((delta>0).sum()+.5*(delta==0).sum())/denom)<1.e-9
  ranks.append(dict(**aux,x_auc=raw))
  for mode,arr in values.items():
   k,c=groups(arr[keep]);p=np.bincount(k,g);q=c-p
   tied=int((p*q).sum())
   attainable=auc_score((p/c)[k],g)
   assert attainable<=1-.5*tied/denom+1e-10 and attainable>=.5-1e-10
   agg.append(dict(**aux,mode=mode,tied=tied,correct=int(np.maximum(p,q).sum()),upper_auc=attainable))
 return agg,ranks
def main():
 with ProcessPoolExecutor(4)as pool:res=list(pool.map(check,plan))
 details=[r for pair in res for r in pair[0]]
 scores=[r for pair in res for r in pair[1]]
 writecsv('pair_details.csv',details);writecsv('current.csv',scores)
 table=[]
 for tag in sorted(set(r['mode'] for r in details)):
  a=[r for r in details if r['mode']==tag]
  pairs=sum(r['pairs']for r in a);tie=sum(r['tied']for r in a)
  table.append(dict(mode=tag,sources=len(a),receivers=sum(r['fg']+r['bg']for r in a),pairs=pairs,tied=tie,unresolved=tie/pairs,having_ties=sum(r['tied']>0 for r in a),mean_unresolved=np.mean([r['tied']/r['pairs']for r in a]),mean_upper_auc=np.mean([r['upper_auc']for r in a])))
 writecsv('pairs.csv',table)
 print('actual x',len(scores),np.mean([r['x_auc'] for r in scores]))
 print(*table,sep='\n')
if __name__=='__main__':main()
