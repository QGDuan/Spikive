"""Check continuous W and B on signed fixed fixtures in both training and deployed code."""
from settings import *
from receiver import *
import subprocess
th.set_num_threads(1)
rng=np.random.default_rng(120121)
def fixture():
    f=rng.normal(size=(13,32));f/=np.linalg.norm(f,axis=1,keepdims=True)
    x=rng.uniform(-1,1,13)
    att=np.exp(f@f[0]);ctx=att@f/att.sum()-f[0]
    sh=rng.uniform(0,1,(13,12));sh[:,0]=1.;sh[:,1]=0.
    sim=rng.uniform(0,1,sh.shape);sim[:,0]=1.
    age=rng.integers(0,7,size=sh.shape);age[:,0]=0
    events=np.stack([sh*sim,2*sh-1,2*sim-1,age],axis=-1)
    inputs=np.column_stack([x,f@f[0],f@ctx,np.ones(len(x)),np.zeros((13,4)),events.reshape(len(x),48)])
    fields=[]
    for path in sorted((C/'fit').glob('*/*/*.json')):
        fields.append(read(path)['weights'])
    assert len(fields)==len(VERSIONS)*len(ROUNDS)*len(keys())
    params=np.array(fields)
    z=voltage(th.tensor(params),th.tensor(inputs[None]).expand(len(params),-1,-1)).numpy()
    js="""const {receiver14}=require(process.argv[1]);
const {w,f,sh,sim,x,age}=JSON.parse(require('fs').readFileSync(0));
const a=Uint32Array.from({length:12},(_,i)=>i+1);
const out=w.map(p=>{
 const cell=receiver14(p,f.flat(),a);cell.read(0);
 return f.map((v,i)=>{
   const cs=v.reduce((s,u,k)=>s+u*f[0][k],0),delta=cell.feedback(i,x[i],cs);
   const m=sh[i].reduce((s,u,k)=>s+cell.conductance(u,sim[i][k])*p[4]**age[i][k],0);
   return p[0]+p[1]*x[i]+p[2]*cs+delta+p[3]*m/(1+m)
 })
}); console.log(JSON.stringify(out))"""
    args=dict(w=fields,f=f.tolist(),sh=sh.tolist(),sim=sim.tolist(),age=age.tolist(),x=x.tolist())
    a=np.array(json.loads(subprocess.check_output(['node','-e',js,S/'worker29.js'],input=json.dumps(args).encode())))
    err=np.abs(a-z)
    assert err.max()<1.e-10
    return dict(models=len(params),rows=a.size,max_abs=float(err.max()))
def updates():
    control=[]
    for s in keys():
        ref=read(C/f'refs/{s}.json')
        assert ref['clockError']==ref['terminalError']==0
        for r in ROUNDS:
            f=[read(C/f'fit/{r}/{s}/{v}.json') for v in VERSIONS]
            assert len({str(a['initial'][:5]) for a in f})==len({a['steps'] for a in f})==len({a['rows'] for a in f})==1
            for a in f:
                v=a['version'];p=np.array(a['weights'])
                assert np.any(p[5:8])==flags(v)['joint']
                assert np.any(p[40:])==flags(v)['mlp']
                assert np.any(p[10:40:4])==flags(v)['context']
                assert np.array_equal(a['end'],ref['calls']['sphere']['x'])
                assert a['steps']==ref['calls']['receiver']['accepted']
                assert a['initial'][:5]==ref['calls']['receiver']['initial']
        control.append([s,ref['train'],ref['calls']['receiver']['accepted'],ref['calls']['sphere']['accepted']])
    return control
if __name__=='__main__':
    checks=fixture();checks['inputs']=updates();write(C/'checks/numerical.json',checks)
    print(checks['models'],checks['rows'],checks['max_abs'])
