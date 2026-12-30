"""Same address field, marginalise view support with one unit of prior precision."""
from emit import *
import time
B=D.parent/'spikive-v30/masked'
def prepare(s):
 for _ in range(240):
  if (V/f'metrics/cover15/diagnostics/{s}.json').exists():break
  time.sleep(1)
 d=V/'work/models'/s;pre=js(d/'survey.json')
 name=s+'_sam2';root=V/'work'
 def p(k,b='eval/learn/srisk8'):return root/k/b/(name+'.aff')
 def mat(p):return np.fromfile(p,'u1').reshape(2048,2048).astype('f4')
 n=pre['Dense'];a=pre['DenseArc'];c=p('fix45','learn/contrast')
 with np.load(B/'v12cue'/(name+'.npz'))as z:
    v=np.stack([z['v'+str(i)]for i in range(len(js(B/f'ready/{s}.json')['train']))]).astype('f4')
 E=v.T@v;C=mat(c);S=mat(p('fix45'));A=mat(p('fix45','learn/assoc'))
 assert np.isfinite(E).all() and C.max()==255
 m=dict(Fix15=dict(matrix=str(p('fix15'))),FixCover=dict(base='coverage',matrix=str(p('cover15'))),FixDense=n|dict(matrix=str(p('fix45'))),FixArc=a|dict(matrix=str(p('fix45'))),Cnear=n|dict(matrix=str(c)),Carc=a|dict(matrix=str(c)))
 for key,X in [('Evidence',(C*E+S)/(E+1)),('Joint',(C**.5*S**.5)),('Equal',(C+S)/2),('Mutual',np.sqrt(C*C.T))]:
    t=d/(key+'.aff');np.rint(X.clip(0,255)).astype('u1').tofile(t)
    m[key]=a|dict(matrix=str(t))
    if key in ('Evidence','Equal'):m[key+'Near']=n|dict(matrix=str(t))
 save(d/'check.json',m)
 emit((s,'check','dev'))
if __name__=='__main__':
 with ProcessPoolExecutor(5)as pool:list(pool.map(prepare,sorted(js(V/'metrics/masked/plan.json'),key=lambda s:(s not in ('d_kitchen','d_stump'),s))))

