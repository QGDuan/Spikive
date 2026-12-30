from paths import *
def verify():
 plan=read(V/'metrics/plan.json');checked=0
 for name,digest in plan['sha'].items():
  p=(R/'ref24' if name.startswith('code/')else V)/name
  assert sha(p.read_bytes())==digest,name;checked+=1
 summary=[]
 for s,t in TAGS:
  tag=s+'_'+t;x,f,_,_=inputs(s,t);g=adj(s,len(x));c,W,w,r=control(s,t,x,f,g)
  root=M/'refit'
  assert sha(g)==sha((root/f'adj/{s}.adj').read_bytes())
  a=read(root/f'time12/{tag}.json');b=read(root/f'end14/{tag}.json')
  assert a['w']==w and b['sphere']==r
  with np.load(root/f'links/{tag}.npz')as y, np.load(P/f'links/{tag}.npz')as z:
   assert set(y.files)==set(z.files) and all(np.array_equal(y[k],z[k]) for k in z.files)
  meta=read(root/f'links/{tag}.json')
  assert meta['feature']==sha(f) and meta['xyz']==sha(x) and meta['adj']==sha(g)
  summary.append(dict(scene=s,teacher=t,xyz=sha(x),feature=sha(f),addr=sha(c),W=sha(W),graph=sha(g),receiver=sha(np.array(w)),readout=sha(np.array(r))))
 print(checked,len(summary));write(R/'metrics/verify24.json',dict(checks=checked,reproduced=summary))
if __name__=='__main__':verify()
