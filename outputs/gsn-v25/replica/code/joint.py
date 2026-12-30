"""Fit address-local synaptic scale and receiver bias jointly. No image or prompt IO."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
from paths import *
from receiver import t, balance, design, threshold, expit, minimize
from concurrent.futures import ProcessPoolExecutor
D=R/'replica'
def estimate(pair):
 s,te=pair;k=f'{s}_{te}';root=M/'native'
 x,f,_,meta=inputs(s,te)
 g=np.fromfile(root/f'adj/{te}/{s}.adj','<u4').reshape(-1,12)
 rec=read(root/f'time12/{k}.json');stamp=read(M/f'own/{k}.json')
 assert sha(f)==stamp['feature']==rec['feature_sha'] and sha(x)==stamp['xyz'] and sha(g)==stamp['adj']
 w0=np.array(rec['w']);f=t.unit(f);f.setflags(write=False)
 with np.load(M/f'own/{k}.npz')as z:c=z['codes'];r=z['scale']
 with np.load(root/f'links/{k}.npz')as z:S=z['F24'];L=z['Wide24']
 assert sha(c)==stamp['codes'] and sha(r)==stamp['scale']
 K=len(S)
 count=rec['receivers'];X,J,y,fold,q=t.trials(x,f,g,count,np.random.default_rng(t.SEED))
 train=fold!=0;test=~train
 assert rec['q_train_sha']==sha(q[train]) and rec['q_hold_sha']==sha(q[test])
 rng=np.random.default_rng(t.SEED);valid=np.flatnonzero(t.dot(f,f)>.5)
 base=rng.choice(valid,count,replace=False);a,b=t.pairs(x,base,valid,rng)
 tag=np.zeros(len(x),'i4');tag[base]=a;a=tag[q];tag[base]=b;b=tag[q]
 assert np.allclose(t.dot(f[q],f[a]),X[:,2]) and np.array_equal(t.dot(f[a]-f[b],f[q])>0,y>0)
 T=threshold(f,g);A=c[a];B=c[b];target=c[q]
 # The external rival is present only at fit time. A relative victory does not assert membership.
 SA=S[A,target]/255.;SB=S[B,target]/255.
 da=L[A,target]/255.-SA;db=L[B,target]/255.-SB
 cap=(((1+t.dot(f[q,None],f[g[q]]).clip(-1,1))/2)*(c[g[q]]!=0)).sum(1)
 ok=((y>0)&(X[:,1]>0)&(X[:,2]>=T)&((SA>0)|(SA+da>0)))|((y==0)&(X[:,1]<0)&(X[:,2]<T))
 # Voltage surrogate uses affine direct support, not the full reciprocal query or binary spikes.
 u=expit(4*(X[:,2]-T)/max(.05,1-T))
 envelope=np.c_[np.ones(len(q)),2*(.75*SA+.25*u)-1,X[:,2],y*cap/(1+cap)]
 stim=design(X,J,w0[4]);eta=2/(1+g.shape[1])
 def dataset(sel):
  a=np.flatnonzero(sel);d=np.flatnonzero(sel&ok)
  # Three kinds of supervision from one field: response, relative ranking, boundary feasibility.
  pairX=np.zeros((len(a),4));pairX[:,1]=2*(SA[a]-SB[a])
  F=np.vstack((stim[a],pairX,envelope[d]));Y=np.r_[y[a],y[a],y[d]]
  H=np.r_[balance(y[a]),np.ones(len(a)),eta*balance(y[d])]
  i=np.r_[A[a],A[d]];v=np.r_[2*da[a],1.5*da[d]];j=B[a];z=-2*db[a]
  return F,Y,H,i,v,j,z,len(a)
 fitdata=dataset(train);validation=dataset(test)
 # b=beta/2-gamma-G-slack makes W=0 an actual no-support limit, not a tunable mask.
 C=np.array([[-1,.5,-1,-1],[0,1,0,0],[0,0,1,0],[0,0,0,1.]])
 def terms(h,dataset,reg):
  F,Y,H,i,v,j,z,n=dataset
  w=C@h[:4];beta=w[1];frac=h[4:];Q=beta*frac
  logits=F@w;logits[n:]+=v*Q[i];logits[n:2*n]+=z*Q[j]
  residual=H*(expit(logits)-Y);loss=H*np.logaddexp(0,(1-2*Y)*logits)
  if not reg:
   return dict(bce=float(loss[:n].mean()),rival_bce=float(loss[n:2*n].mean()),boundary_loss=float(loss[2*n:].sum()/H[2*n:].sum()),weighted=float(loss.sum()/H.sum()))
  gw=F.T@residual
  gq=np.bincount(i,v*residual[n:],minlength=K)+np.bincount(j,z*residual[n:2*n],minlength=K)
  dr=Q-beta*r
  total=loss.sum()+.5*(w[1:]@w[1:]+dr@dr)
  gw[1:]+=w[1:];gw[1]-=dr@r;gq+=dr
  gw[1]+=frac@gq
  return total,np.r_[C.T@gw,beta*gq]
 init=np.r_[np.linalg.solve(C,w0[:4]),r]
 result=minimize(lambda h:terms(h,fitdata,True),init,jac=True,method='L-BFGS-B',
                 bounds=[(0,None)]*4+[(0,1)]*K,options={'maxiter':600,'ftol':1e-13,'gtol':1e-7,'maxcor':12})
 assert result.success and np.isfinite(result.x).all(),result.message
 h=result.x;w=C@h[:4];frac=h[4:]
 # Check the projected gradient in feasible coordinates. The loss is convex in (w,Q), where Q=beta*frac.
 assert w[1]>1e-6
 obj,grad=terms(h,fitdata,True);gstep=h-grad
 gstep[:4]=gstep[:4].clip(0);gstep[4:]=gstep[4:].clip(0,1)
 err=float(abs(h-gstep).max())
 W=np.rint((1-frac[:,None])*S+frac[:,None]*L).clip(0,255).astype('u1')
 assert not W[:,0].any() and not W[0].any() and np.all(np.diag(W)[1:]==255)
 # Freeze the same trained leak and the same terminal readout as Own25.
 z=dict(scene=s,teacher=te,xyz=sha(x),feature=sha(f),adj=sha(g),codes=sha(c),short=sha(S),long=sha(L),scale_prior=sha(r),W=sha(W),scale=sha(frac),
        w0=w0.tolist(),w=np.r_[w,w0[4]].tolist(),learned_slack=float(h[0]),trials=int(train.sum()),held=int(test.sum()),
        direct_pairs=int(np.count_nonzero((da[train]!=0)|(db[train]!=0))),
        train_sha=sha(q[train]),held_sha=sha(q[test]),before=terms(init,validation,False),after=terms(h,validation,False),
        nit=result.nit,objective=obj,projected_gradient=err,scale_shift=float(np.mean(abs(frac-r)[c[c>0]])),
        changed=int(np.count_nonzero(np.load(M/f'own/{k}.npz')['F25']!=W)))
 np.savez_compressed(D/f'models/{k}.npz',W=W,scale=frac)
 write(D/f'models/{k}.json',z)
 print(k,z['nit'],np.round(z['w'],3),z['changed'],round(err,5),flush=True)
 return z
if __name__=='__main__':
 with ProcessPoolExecutor(5)as p:write(D/'metrics/fit.json',list(p.map(estimate,TAGS)))
