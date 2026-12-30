"""One click, complete fronts, one immutable 3-D answer per method. No scorer imports."""
from trace_engine import *
from engine import Field as DualField
HOME=Z;ROOT=Z/"trace";Z=ROOT
import shutil,resource
ARMS=['Trace','TraceShared','TraceSum']
PL=Z/'metrics/plan.json';SD=HOME/'confirm/judge/seeds.csv';PLK=Z/'metrics/predictions.json'
def plan():
    assert not PL.exists() and not (HOME/'confirm/judge/reference.csv').exists()
    inputs=[f for k in ('code','fields')for f in sorted((Z/k).glob('*'))if f.is_file()]
    inputs+=[Z/'validation/check.py',Z/'validation/numpy.json',Z/'work/step.so',HOME/'confirm/metrics/plan.json',SD,HOME/'work/current.so',HOME/'metrics/inputs.json']
    for s in SCENES:
        a=read(Z/f'fields/{s}_sam2_Trace.json');b=read(HOME/f'models/{s}_sam2_Dual.json')
        for k in ('n','tokens','xyz','lookup','trainsha','valsha','graph','outgoing','stimulus'):assert a[k]==b[k],k
        assert a['finite_difference_max']<1.e-5 and min(a['gain'])>0
    save(PL,dict(primary='Trace',arms=ARMS,role='prospectively locked supplement, no change to confirm primary',
     method='Dual questions and distance, learned receiver shunt, reciprocal reference and separate decay per role. Compare with tied retention and unshunted readout interventions.',
     endpoint='same in-frame views, scene and object mean IoU, small false positives and large recall. Held training views never evaluation SAM2 masks.',
     sha={os.path.relpath(k,Z):hd(k)for k in inputs}))
    print(hd(PL))
def check():
    assert all(hd(Z/k)==h for k,h in read(PL)['sha'].items())
def seeds(s):
    with SD.open(encoding='utf-8-sig')as f:a=[(int(x['q']),int(x['seed']))for x in csv.DictReader(f)if x['scene']==s and x['teacher']=='sam2']
    assert list(range(len(a)))==sorted(i for i,k in a)and len(a)
    return np.array([j for i,j in sorted(a)],'i4')
def pack(n,a):
    m=np.zeros(n,'u1');m[a]=1;assert m.sum()==len(a)
    return np.packbits(m)
def predict(rec,arm,sd):
    tag=rec[0];name=tag+'_'+arm;out=Z/'predictions'/(name+'.npz')
    assert not out.exists()
    net=(DualField(rec) if arm=='Dual'else Field(rec,arm));n=net.n;raw=[];expected=[];sizes=[];chosen=[];member=[];relay=[];touched=[];events=[]
    for rd in range(-3,7):
        for index in range(len(sd)):
            j=(index+rd+3)%len(sd);z=int(sd[j])
            c0=time.process_time_ns();t0=time.perf_counter_ns()
            r=net.click(z,False)
            wall=(time.perf_counter_ns()-t0)*1e-6;cpu=(time.process_time_ns()-c0)*1e-6
            raw.append(dict(q=j,round=rd,ms=r.pop('ms'),wall_ms=wall,cpu_ms=cpu))
            r.update(ids=sha(net.ids[:r['n']]))
            if rd==-3:expected.append(r)
            else:assert r==expected[j]
    med=[float(np.median([a['ms']for a in raw if a['q']==j and a['round']>=0]))for j in range(len(sd))]
    for j,seed in enumerate(sd.tolist()):
        pr=net.click(seed);full=net.click(seed,prune=False)
        for k in ('ids','relay','touch','history'):assert np.array_equal(pr[k],full[k]),(name,j,k)
        ids=pr.pop('ids');emit=pr.pop('relay');touch=pr.pop('touch');hist=pr.pop('history')
        pr.pop('ms');pr['ids']=sha(ids)
        assert pr==expected[j]
        assert hist.sum(0).tolist()==[len(emit)-int(seed>=0),len(ids)-int(seed>=0),pr['events']]
        assert np.unpackbits(touch,count=n).sum()==pr['touched']
        mb=pack(n,ids);rb=pack(n,emit)
        assert not ((mb|rb)&~touch).any() and np.unpackbits(mb&rb).sum()==pr['overlap']
        assert seed<0 or seed==ids[0]==emit[0]
        chosen.append(ids);sizes.append(len(ids));member.append(mb);relay.append(rb);touched.append(touch)
        tests=[]
        if arm=='Trace':
            for amp in [0.,.9,1.1]:
                r=net.click(seed,gain=amp);m2=pack(n,r['ids']);f2=pack(n,r['relay'])
                tests.append(dict(gain=amp,n=r['n'],fired=r['fired'],xor_m=int(np.unpackbits(mb^m2).sum()),xor_r=int(np.unpackbits(rb^f2).sum())))
                if arm=='Trace':
                    if amp==0.:assert r['n']==r['fired']==int(seed>=0)
                    # Early firing can change arrivals and leakage, so do not assume monotonicity.
        events.append(dict(**pr,ms=med[j],q=j,relay_sha=sha(emit),touch_sha=sha(touch),history=hist.tolist(),gain_tests=tests))
    rb=np.stack(relay)
    np.savez_compressed(out,ids=np.concatenate(chosen),seeds=sd,offsets=np.r_[0,np.cumsum(sizes)],ms=np.array(med),
              touched_bits=np.stack(touched),member_bits=np.stack(member),fired_bits=rb,relay_bits=rb,
              **{k:np.array([e[k]for e in events],'i4')for k in ['same','cross','terminal']})
    save(Z/'events'/(name+'.json'),dict(tag=tag,arm=arm,n=n,seeds=sd.tolist(),load_ms=rec[-1],build_ms=net.create_ms,
       par=net.par.tolist(),memory=net.memory,raw=raw,out=events,prediction_sha=hd(out),max_process_KiB=resource.getrusage(0).ru_maxrss))
    print(name,len(sd),sum(sizes),round(np.median(med),3),round(max(med),3),flush=True)
    net.close()
def evaluate():
    check();assert os.sched_getaffinity(0)=={7}
    for index,s in enumerate(SCENES):
        rec=load(s);sd=seeds(s);arms=ARMS
        for a in arms[index%len(arms):]+arms[:index%len(arms)]:predict(rec,a,sd)
        del rec
def finish():
    check();assert not PLK.exists()
    for s in SCENES:
        for arm in ARMS:
            p=Z/f'predictions/{s}_sam2_{arm}.npz'
            assert hd(p)==read(Z/'events'/p.with_suffix('.json').name)['prediction_sha']
            with np.load(p)as d:assert np.array_equal(d['seeds'],seeds(s))
    arr=sorted((Z/'predictions').glob('*.npz'));assert len(arr)==len(SCENES)*len(ARMS)
    save(PLK,dict(plan=hd(PL),seeds=hd(SD),sha={str(k.relative_to(Z)):hd(k)for k in arr+sorted((Z/'events').glob('*.json'))}))
    print('All predictions sealed',len(arr),hd(PLK))
if __name__=='__main__':{'plan':plan,'evaluate':evaluate,'finish':finish}[sys.argv[1]]()
