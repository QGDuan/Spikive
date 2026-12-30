"""Exercise an archive-only launch and check positive/negative editing outside all score sets."""
from session import Session
from start import *
sys.path.insert(0,str(J.parent/'gsn-v22/runtime/prompts'))
from decoder import PromptDecoder
t0=time.perf_counter()
p=LIVE/'scan97/sam1.ply'
was_cached=p.exists()
with Session('scan97','sam1',method='U23',backend='fast')as srv:
    proof=meta(J/'metrics/proof/scan97_sam1_U23.json')
    prompt=PromptDecoder(srv)
    q=prompt.query(view=1,x=413,y=165,includeIds=True)
    assert q['idsHash']==proof['trace']['rec'][3]['sha']
    plus=prompt.query(add=dict(view=1,x=439,y=157,label=1),includeIds=True)
    minus=prompt.query(add=dict(view=1,x=392,y=177,label=0),includeIds=True)
    assert set(minus['ids'])<set(plus['ids'])
    assert prompt.query(undo=True)['idsHash']==plus['idsHash']
    assert prompt.query(undo=True)['idsHash']==q['idsHash']
    print(json.dumps(dict(cached=was_cached,readiness=srv.info['startupMs'],elapsed=time.perf_counter()-t0,physical=meta(p)['ply_sha'],
                 edits=[dict(count=y['n'],sha=y['idsHash'])for y in [q,plus,minus]],undo='verified',source='scan97_sam1',method='U23')))

