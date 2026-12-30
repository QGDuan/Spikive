"""Blind one-click run. Does not import the scorer, infer test target size or load masks."""
from engine import *
import resource
from importlib.util import spec_from_file_location,module_from_spec
def field_module(path,name):
    spec=spec_from_file_location(name,Z/path)
    mod=module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
context=field_module('context/code/engine.py','context28')
trace=field_module('trace/code/trace_engine.py','trace27')
def select(rec,arm):
    if arm=='Trace':return trace.Field(rec,arm)
    if arm=='Context':return context.Field(rec,arm)
    if arm=='Reach':return context.Field(rec,'Context',Z/'reach/models')
    return Field(rec,arm)
ARMS='Trace Context Reach Static Fixed Instant Hold Outbound Adaptive'.split()
PL=Z/'metrics/plan.json';SD=Z/'judge/seeds.csv';PLK=Z/'metrics/predictions.json'
def plan():
    assert not PL.exists() and not (Z/'eval/reference.csv').exists()
    inputs=[f for k in ('code','models')for f in sorted((Z/k).glob('*'))if f.is_file()]
    inputs.extend([Z/f for f in ('metrics/inputs.json','metrics/stencil.json','work/current.so','work/step.so')])
    inputs+=[Z/'metrics/maps.json',Z/'trace/work/step.so',Z/'context/work/step.so',Z/'reach/addresses.json']
    for folder in ['trace/code','trace/fields','context/code','context/models','reach/models','reach/code','raw/code']:
        inputs.extend([f for f in sorted((Z/folder).iterdir()) if f.is_file()])
    inputs.extend(sorted((D/'graph').glob('*_rivals.npy')))
    for s in SCENES:
        for path,method in [('context/models','Context'),('reach/models','Context'),('trace/fields','Trace')]:
            old=Z/path/f'{s}_sam2_{method}'
            a=read(old.with_suffix('.json'))
            assert a['tokens']==read(Z/'metrics/inputs.json')[s]['tokens'] and a['sha']==hd(old.with_suffix('.npz'))
        table=[read(Z/'models'/f'{s}_sam2_{arm}.json')for arm in ('Adaptive','Static','Fixed')]
        for k in ('n','tokens','xyz','lookup','trainsha','valsha','graph','energy','edges','origin'):
            assert all(x[k]==table[0][k]for x in table),k
        assert all(x['finite_difference_max']<1e-5 for x in table)
        assert table[0]['hold']['spread']>0 and table[2]['hold']['spread']<1e-8
        assert table[0]['hold']['rho_quantiles'][5]>table[0]['hold']['rho_quantiles'][1]
        assert table[1]['hold']['rho_quantiles'][5]==table[1]['hold']['rho_quantiles'][1]
        for a in table:
            assert hd(Z/'models'/f"{s}_sam2_{a['arm']}.npz")==a['sha']
    save(PL,dict(primary='Adaptive',baseline='Reach',arms=ARMS,teacher='sam2',scenes=SCENES,
      inputs='Frozen SAM2.1 large native 256D float32 vision_features read intact, shared physical geometry and visibility, no membership labels, postprocessing, spatial clustering, other representations, threshold fitting or mask losses.',
      experiment='One positive 3D seed per source. Reproject the same ordered ids into all held views. Independent SAM2 2D per view is for scoring only. No relay branch in V28 and V29. V27 keeps its own relay state.',
      methods={'Reach':'V28 Reach retrained on native input','Context':'V28 Context retrained','Trace':'V27 Trace retrained, relay and membership independent','Adaptive':'joint W,B,length and conductance. 7-step local recurrence. Paired physical addresses. No relay-only state.',
        'Static':'retrain conditional carry coefficients fixed at zero but learn retention intercept',
        'Fixed':'retrain with a single field-wide length and conditional retention',
        'Instant':'identical weights, disable memory', 'Hold':'identical weights, retain full memory',
        'Outbound':'remove only reciprocal additions at inference'},
      endpoint='All alternate views, average views per click then equal scenes. Primary Adaptive vs Reach. Separately report first-time whole entities vs old, area >=5% and <1%, recall, zero contact, weak, rejected, other-object spill. Do not select on reference.',
      timing='CPU5 resident core, 3 warmups then median of 7 measurements per query',
      sha={str(k.relative_to(Z)):hd(k)for k in inputs}))
    print('Locked',hd(PL),len(inputs))
def check():
    cfg=read(PL);assert cfg['arms']==ARMS and all(hd(Z/k)==h for k,h in cfg['sha'].items())
    assert read(Z/'eval/protocol.json')['sha']['seeds']==hd(SD)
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
    net=select(rec,arm);n=net.n;raw=[];expected=[];sizes=[];chosen=[];member=[];relay=[];touched=[];events=[]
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
        if arm=='Adaptive':
            for amp in [0.,.9,1.1]:
                r=net.click(seed,gain=amp);m2=pack(n,r['ids']);f2=pack(n,r['relay'])
                tests.append(dict(gain=amp,n=r['n'],fired=r['fired'],xor_m=int(np.unpackbits(mb^m2).sum()),xor_r=int(np.unpackbits(rb^f2).sum())))
                if amp==0.:assert r['n']==r['fired']==int(seed>=0)
        if arm!="Trace":assert np.array_equal(mb,rb)and pr['terminal']==0
        events.append(dict(**pr,ms=med[j],q=j,relay_sha=sha(emit),touch_sha=sha(touch),history=hist.tolist(),gain_tests=tests))
    rb=np.stack(relay)
    np.savez_compressed(out,ids=np.concatenate(chosen),seeds=sd,offsets=np.r_[0,np.cumsum(sizes)],ms=np.array(med),
              touched_bits=np.stack(touched),member_bits=np.stack(member),fired_bits=rb,relay_bits=rb,
              **{k:np.array([e[k]for e in events],'i4')for k in ['same','cross','terminal']})
    save(Z/'events'/(name+'.json'),dict(tag=tag,arm=arm,n=n,seeds=sd.tolist(),load_ms=rec[-1],build_ms=net.create_ms,
       par=net.par.tolist(),memory=net.memory if net.memory>=0 else 'conditional',raw=raw,out=events,prediction_sha=hd(out),max_process_KiB=resource.getrusage(0).ru_maxrss))
    print(name,len(sd),sum(sizes),round(np.median(med),3),round(max(med),3),flush=True)
    net.close()
def evaluate():
    check();assert os.sched_getaffinity(0)=={5}
    for index,s in enumerate(SCENES):
        rec=load(s);sd=seeds(s);arms=ARMS;offset=index%len(arms)
        for a in arms[offset:]+arms[:offset]:
            if (Z/f'events/{s}_sam2_{a}.json').exists():continue
            predict(rec,a,sd)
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
