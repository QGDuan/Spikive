from pathlib import Path
import json
p=Path('code/fit33.py').read_text()
def r(a,b):
 global p
 assert a in p,a
 p=p.replace(a,b)
r('from brain import *','from tri import *')
r('in joint','in theta')
r('zip(joint','zip(theta')
r('len(joint)','len(theta)')
r('local,temporal,neighbors=v','local,temporal,neighbors,fl,fa=v')
r('a=Circuit(e,R,A);b=Circuit(e,R,H)','a=Triple(e,R,A);b=Triple(e,R,H)')
r("    w=c.weights(proposal)","    w=c.weights(proposal)")
r("    for seed in idx.tolist():\n        out,z=c.respond(seed,proposal,w,dst)",'''    for ix,seed in enumerate(idx.tolist()):
        tier=(ix+int(c is B0))%3 if pass_id else 2
        if pass_id:
            turns,z=c.run(seed,proposal,w,dst)
            out=turns[tier]
        else:out,z=c.respond(seed,proposal,w,dst)''')
r("record=dict(near=", "record=dict(tier=t.full((len(ii),),tier,device='cuda',dtype=t.long),near=")
r('log.append(dict(seed=seed','log.append(dict(tier=tier,seed=seed')
r('310407+pass_id','310407')
r(" mismatch=(U>=0)!=r['fired']",''' if pass_id:
    U-=(r['tier']<2)*(proposal['inhibit']*r['debt']+proposal['adapt']*r['delay'])
    U-=(r['tier']==0)*(proposal['fine_local']*r['debt']+proposal['fine_adapt']*r['delay'])
 mismatch=(U>=0)!=r['fired']''')
r(' assert not mismatch.any() or U[mismatch].abs().max()<1.e-5',' if not pass_id:assert not mismatch.any() or U[mismatch].abs().max()<1.e-5')
r("return r,dict(starts=log", "r['phase']=pass_id;return r,dict(starts=log")
r(' y=t.sigmoid(target);yp=t.sigmoid(target-change)',""" y=t.sigmoid(target);ym=t.sigmoid(target-change)
 yp=t.sigmoid(target-design['fine']*change)""")
r("""    small=U-p[12]*r['debt']-p[13]*r['delay']
    fine_ce=((sig(small)-yp*small)*ok).sum()/ok.sum()
    ce=(ce+fine_ce)*.5""","""    middle=U-p[12]*r['debt']-p[13]*r['delay']
    small=middle-p[15]*r['debt']-p[16]*r['delay']
    if r['phase']:
        l2=(r['tier']==2)&ok;l1=(r['tier']==1)&ok;l0=(r['tier']==0)&ok
        ce=((sig(U)-y*U)*l2).sum()/l2.sum()
        mid_ce=((sig(middle)-ym*middle)*l1).sum()/l1.sum()
        fine_ce=((sig(small)-yp*small)*l0).sum()/l0.sum()
    else:
        mid_ce=((sig(middle)-ym*middle)*ok).sum()/ok.sum()
        fine_ce=((sig(small)-yp*small)*ok).sum()/ok.sum()
    ce=(ce+mid_ce+fine_ce)/3.""")
r('params=np.array([-.5,3.,1.,.8,3.,3.,3.,0.,0.,0.,0.,0.,0.,0.,0.])','params=np.array([-.5,3.,1.,.8,3.,3.,3.]+[0.]*10)')
r(" args=t.tensor(params"," bounds+=bounds[12:14]\n args=t.tensor(params")
r('    models[name]=dict(rec.pop','    models[name]=dict(rec.pop')
r(' assert not e.token.requires_grad',""" if any(v[1].get('refit') for v in controls.values()):
    oldinfo=dict(info);initial=dict(models)
    for name,(mode,config)in controls.items():
        if not config.get('refit'):continue
        with t.no_grad():batch,check=traces(e,a,b,initial[name],pass_id=1)
        qr=fit(batch,mode,config)
        models[name]=dict(qr.pop('parameters'),law=config['law'],angle=config['angle'])
        info[name]=dict(qr,design=config,mode=mode,initial=initial[name],first=oldinfo[name],again=check)
        del batch
 assert not e.token.requires_grad""")
Path('code/train.py').write_text(p)
base=json.load(open('explore/config.json'))['Smooth'][1]
configs={k:['V33',dict(base,**kw)]for k,kw in {
'Nested':dict(cost=1.,refund=.25,fine=2.),
'Anchor':dict(cost=1.,refund=.25,fine=2.,smooth=False),
'Lower':dict(cost=1.,refund=.0,fine=2.),
'Sustain':dict(cost=1.,refund=.5,fine=2.),
'Coupled':dict(cost=1.,refund=.25,fine=2.,neighbor=.5),
'Replay':dict(cost=1.,refund=.25,fine=2.,refit=True)}.items()}
d=Path('triple');d.mkdir(exist_ok=True);(d/'config.json').write_text(json.dumps(configs,indent=1))
