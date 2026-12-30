"""One click, complete fronts, one immutable 3-D answer per method. No scorer imports."""
from engine import *
import shutil,resource
ARMS='F25 Radius Tied Additive Dual RelayMask MemberOnly NoMemory ShuffleW NoPreview'.split()
PL=Z/'metrics/plan.json';SD=Z/'judge/seeds.csv';PLK=Z/'metrics/predictions.json'
def plan():
    assert not PL.exists() and not (Z/'judge/reference.csv').exists()
    inputs=[f for k in ('code','models','baseline/code')for f in sorted((Z/k).glob('*'))if f.is_file()]
    inputs += [Z/s for s in ('validation/numpy.json','analysis/check.py','metrics/inputs.json','work/current.so','work/step.so','baseline/run.sh','baseline/metrics/audit.json','baseline/metrics/source_check.json')]
    for s in SCENES:
        a=[read(Z/'models'/f'{s}_sam2_{arm}.json') for arm in ('Dual','Tied','Additive')]
        for k in ('n','tokens','xyz','lookup','trainsha','valsha','graph','outgoing','stimulus'):
            assert all(x[k]==a[0][k]for x in a),k
        assert all(x['finite_difference_max']<1e-5 for x in a)
        assert min(a[0]['gain'])>0 and 0<a[0]['weights']['rho']<1
    save(PL,dict(primary='Dual',baseline='F25',second='Radius',arms=ARMS,teacher='sam2',scenes=SCENES,
      inputs='frozen SAM2.1 large vision_features float32, unmodified. xyz, optical lookup and graph from V26 only, independently fitted per field under a single recipe.',
      experiment='one 3D click per source per method. held poses scored independently with SAM2 only after model lock. No segmentation/mask or instance targets in training.',
      methods={'Dual':'two conditional rates and two independent irreversible commitments; finite memory, joint W and B',
        'Tied':'member-only training, relay on membership','Additive':'same two tasks with free intercepts and nonnegative additive current slopes',
        'RelayMask':'Dual, read the relay set instead','MemberOnly':'Dual, relay iff member','NoPreview':'Dual, replace outlet log factor by zero',
        'NoMemory':'Dual, set rho=0','ShuffleW':'Dual, cycle existing weights within each receiver',
        'F25':'frozen historical V25 control, different upstream feature path','Radius':'frozen historical V26 raw control'},
      endpoint='inside views, equal scenes then equal objects. Large recall and small FP/reference vs BOTH historical baselines. Include low quality cases. Stratify by source reference size, new entity vs subpart/retarget and same-peak views.',
      timing='CPU7, resident core ms 3 warm rounds then per-seed median of 7 rounds; exclude host copy, seed optics and diagnostics',
      sha={str(k.relative_to(Z)):hd(k)for k in inputs}))
    print('Locked',hd(PL),len(inputs))
def check():
    cfg=read(PL);assert cfg['arms']==ARMS and all(hd(Z/k)==h for k,h in cfg['sha'].items())
    assert read(Z/'judge/protocol.json')['sha']['seeds']==hd(SD)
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
    net=Field(rec,arm);n=net.n;raw=[];expected=[];sizes=[];chosen=[];member=[];relay=[];touched=[];events=[]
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
        if arm in ('Dual','Additive'):
            for amp in [0.,.9,1.1]:
                r=net.click(seed,gain=amp);m2=pack(n,r['ids']);f2=pack(n,r['relay'])
                tests.append(dict(gain=amp,n=r['n'],fired=r['fired'],xor_m=int(np.unpackbits(mb^m2).sum()),xor_r=int(np.unpackbits(rb^f2).sum())))
                if arm=='Dual':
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
        rec=load(s);sd=seeds(s);arms=ARMS[2:]
        for a in arms[index:]+arms[:index]:predict(rec,a,sd)
        with np.load(Z/f'predictions/{s}_sam2_Dual.npz')as d, np.load(Z/f'predictions/{s}_sam2_RelayMask.npz')as e:
            assert np.array_equal(d['relay_bits'],e['member_bits'])and np.array_equal(d['touched_bits'],e['touched_bits'])
        del rec
def finish():
    check();assert not PLK.exists()
    for s in SCENES:
        for arm in ARMS:
            p=Z/f'predictions/{s}_sam2_{arm}.npz'
            if arm in ARMS[:2]:
                src=Z/'baseline/predictions'/p.name
                if not p.exists():shutil.copyfile(src,p)
                assert hd(src)==hd(p)
            else:assert hd(p)==read(Z/'events'/p.with_suffix('.json').name)['prediction_sha']
            with np.load(p)as d:assert np.array_equal(d['seeds'],seeds(s))
    arr=sorted((Z/'predictions').glob('*.npz'));assert len(arr)==len(SCENES)*len(ARMS)
    save(PLK,dict(plan=hd(PL),seeds=hd(SD),sha={str(k.relative_to(Z)):hd(k)for k in arr+sorted((Z/'events').glob('*.json'))}))
    print('All predictions sealed',len(arr),hd(PLK))
if __name__=='__main__':{'plan':plan,'evaluate':evaluate,'finish':finish}[sys.argv[1]]()
