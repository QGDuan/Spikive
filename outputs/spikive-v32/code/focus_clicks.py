"""Direct API replay at the same two already-registered kitchen rays. Never used to change a weight."""
from liveC import *
s='d_kitchen';d=T/'metrics/cap'
rays=js(T/'judge/probe/rays.json')[s]
assert rays[4]['view']==rays[5]['view']==9
ids=js(T/'judge/probe/new-seeds.json')[s];a=js(T/'judge/probe/seeds.json')[s]
ref=js(T/f'probe/{s}.json')
for mode in ('V32C','V32B','V32','V31C','V30'):
    rec={}
    ver=int(mode[1:3])
    key=mode if mode!='V30'else'V30Observed'
    params=dict(scene=s,mode=mode)
    call('warm',params,ver=ver)
    for test,query in [('body',[(4,1)]),('cap',[(5,1)]),('corrected',[(5,1),(4,0)])]:
        q=[prompt(rays[i],l) if ver!=30 else dict(id=a[i],label=l)for i,l in query]
        m,ms=call('click',dict(params,prompts=q),ver=ver)
        if len(q)==1:
            x=next(v for v in ref['events']if v['q']==query[0][0]and v['method']==key)
            assert m['sha']==x['sha']
        rec[test]={'http':ms,'input':q,'answer':m}
    save(d/(mode+'.json'),rec)
    print(mode,[r['answer']['fired']for r in rec.values()])

