from pathlib import Path
here=Path(__file__).resolve().parent
prior=here.parents[1]/'raw/code'
s=(prior/'step.cpp').read_text()
s=s.replace(' void step(int seed,', ''' inline void condition(int j,double d,double& base,double& emit)const{
  const float *v=opp+5*j;
  double p=0.,neg=0.,e=0.;int nvalid=0;
  for(int l=0;l<5;l++)if(v[l]>=0.){
   double margin=double(v[l])-d,z=par[0]+par[1]*margin-par[2]*d;
   p+=1./(1.+exp(-z));neg+=1./(1.+exp(z));e+=1./(1.+exp(-par[7]-par[8]*margin));nvalid++;
  }
  base=nvalid?log(p/neg):par[0]-(par[1]+par[2])*d;
  emit=nvalid?e/nvalid:1./(1.+exp(-par[7]+par[8]*d));
 }
 void step(int seed,''')
s=s.replace('state[seed].done=epoch;state[seed].send=flags[seed]?1./(1.+exp(-par[7]-par[8]*opp[seed])):0;', '''state[seed].done=epoch;double v0=0.;
   if(flags[seed])condition(seed,0.,v0,state[seed].send);else state[seed].send=0.;''')
s=s.replace('float d=dist(seed,j);double margin=double(opp[j])-d;','float d=dist(seed,j);')
s=s.replace('double base=par[0]+par[1]*margin-par[2]*d,G=par[3];','double base=0.,G=par[3];condition(j,d,base,q.send);')
s=s.replace('q.send=1./(1.+exp(-par[7]-par[8]*margin));','')
(here/'step.cpp').write_text(s)
s=(prior/'run.py').read_text().replace('from direct import *',"""import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/'raw/code'))
from direct import *
Y=R/'energy'
ARMS=['Energy','ScaleVote']""")
s=s.replace("D/'work/step.so'","Y/'work/step.so'")
s=s.replace("  a='RawLeak'if method=='FlatSH' else method","  a='RawLeak'")
s=s.replace("  self.refs=base+[syn,opp,par]", """  values=np.load(Y/f'models/{tag}.npy')
  assert values.shape==(n,5) and values.dtype==np.float32
  if method=='Energy':
   # E(1+E_raw) followed by log, in place of E(log(1+E_raw)).
   valid=values>=0;count=valid.sum(1)
   r=np.expm1(np.where(valid,values.astype('f8'),0.)).sum(1)
   opp=np.log1p(r/np.maximum(1,count)).astype('f4')
   assert np.isfinite(opp).all()
   opp=np.broadcast_to(opp[:,None],(n,5)).copy()
  else:opp=values
  self.refs=base+[syn,opp,par]""")
s=s.replace("D/f'metrics/smoke/","Y/f'metrics/smoke/").replace("D/f'predictions/","Y/f'predictions/").replace("D/f'events/","Y/f'events/")
(here/'run.py').write_text(s)
s=(prior/'seal.py').read_text().replace('from base import *','from run import *')
s=s[:s.index('def verify():')]+'''def verify():
 m=read(Y/'plan.json')
 for k,v in m['sha'].items():assert hd(R/k)==v,k
 m=read(D/'plan.json')
 for k,v in m['sha'].items():assert hd(R/k)==v,k
def plan():
 assert not (Y/'plan.json').exists()
 assert len(list((Y/'metrics/smoke').glob('*.json')))==64
 files=[p for n in ['code','models','metrics/smoke']for p in (Y/n).rglob('*')]
 files+=[Y/'work/step.so',D/'plan.json']
 m=dict(utc=datetime.now(timezone.utc).isoformat(),arms=ARMS,primary='Energy',rule='Post-hoc tests on frozen raw receiver and sender. Replace mean log distance to five geometrically sampled opponents with log mean exponent (Energy) or mean sigmoid response (ScaleVote). No trained parameter changes.',sha=digest(files))
 save(Y/'plan.json',m);print(len(m['sha']),hd(Y/'plan.json'));verify()
'''+s[s.index('def final():'):].replace("D/","Y/")
(here/'seal.py').write_text(s)
