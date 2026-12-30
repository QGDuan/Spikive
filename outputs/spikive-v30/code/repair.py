"""V30 integrity check: accumulate reproducibility in fp32, reuse identical training inputs."""
from bank30 import *
import inspect,time
name=sys.argv[1];src={'fix45':K,'fix15':F0,'cover15':A}[name]
R=V/'work'/name;md=V/'metrics'/name
views=dense if name=='fix45' else plan
for d in ['ready','eval/learn','learn','tmp']:(R/d).mkdir(exist_ok=True,parents=True)
for d in ['ply','v12cue','heat','models','learn/native','learn/spatial','gsn-v11/ply']:
 if (src/d).exists():link(src/d,R/d)
for s in scenes:link(src/f'eval/{s}.adj',R/f'eval/{s}.adj')
save(R/'gsn-features/plan.json',views)
legacy.K=R;legacy.M=md;legacy.plan=views;legacy.scenes=scenes
os.environ.update(R12=str(R),SELF12_ROOT=str(R/'heat'),SELF12_PHYSICAL=str(R/'eval'),P11_TMP=str(R/'eval'),GSN6_TMP=str(R/'eval'))
import synapses as st
assert st.K==R==st.f.R==st.syn.R==st.vote.R==st.fit.R and st.f.plan==views
fn=inspect.getsource(st.syn.train)
assert fn.count('range(15)')==3
fn=fn.replace('range(15)',"range(len(plan[sc]['train']))").replace('    start=time.time()',"""    start=time.time()
    counts=[];peak=[];bad=[]""")
line=next(l for l in fn.splitlines() if 'hit=2*' in l)
fn=fn.replace(line,"""            old=(C.T*joint[None]).half()@D.half()
            counts.append((~old.isfinite()).sum())
            hit=2*((C.T*joint[None])@D)
            peak.append((hit/2).amax())""")
fn=fn.replace('    scores=[]',"""    bad=torch.stack(counts)
    measurements.update(views=len(v),pairs=len(counts),bad_pairs=int((bad>0).sum()),bad_entries=int(bad.sum()),peak=float(torch.stack(peak).max()))
    scores=[]""").replace("        W=np.rint","        assert p.isfinite().all(),(sc,kind)\n        W=np.rint")
exec(compile(fn,'<v30 synapse fit>','exec'),st.syn.__dict__)
run=inspect.getsource(st.run)
for x in ["cue.compress(s,'sam2');","for kind in ('spatial','native'):f.training(s,'sam2',kind)","link(s);torch.cuda.empty_cache()","multi.run(s,'sam2',(.5,4.,2.),'h');torch.cuda.empty_cache()"]:
 assert x in run
 run=run.replace(x,'')
exec(compile(run,'<v30 apply legacy downstream readout>','exec'),st.__dict__)
(md/'repair.txt').write_text(fn+'\n'+run) if md.exists() else (md.mkdir(parents=True),(md/'repair.txt').write_text(fn+'\n'+run))
st.torch.cuda.set_per_process_memory_fraction(.22)
for s in sys.argv[2:] or sorted(scenes,key=lambda s:(s not in ('d_kitchen','d_stump'),s)):
 p=md/f'diagnostics/{s}.json'
 if p.exists():continue
 assert (R/f'v12cue/{s}_sam2.npz').is_file()
 st.syn.measurements=dict(scene=s,source=str(src))
 with st.torch.no_grad():st.run(s)
 def mat(root,path):
    a=root/path/f'{s}_sam2'
    w=np.fromfile(a.with_suffix('.aff'),'u1').reshape(2048,2048)
    assert (src/path/f'{s}_sam2.idx').read_bytes()==a.with_suffix('.idx').read_bytes()
    return w
 for k,path in [('contrast','learn/contrast'),('final','eval/learn/srisk8')]:
    a=mat(src,path);b=mat(R,path)
    st.syn.measurements[k]=dict(before=int(np.count_nonzero(a)-np.count_nonzero(a.diagonal())),after=int(np.count_nonzero(b)-np.count_nonzero(b.diagonal())),diff=int((a!=b).sum()),sha=digest(b))
 print(st.syn.measurements,flush=True)
 save(p,st.syn.measurements)
 st.torch.cuda.empty_cache()
