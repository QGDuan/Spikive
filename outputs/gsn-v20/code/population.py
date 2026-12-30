"""One smooth receptive-field basis across all addresses. No scene choices."""
from edge import *
def population(st,approve):
    tag=job(*st);p=HERE/f'models/{tag}.json'
    bank=json.loads(p.read_bytes());d=prepare(st)
    tic=time.monotonic()
    r=(d['x'][:,6]+1)/2
    # Rank is computed by the historical mass CDF, with no size labels.
    d['mixture']=r*d['centered']+(1-r)*d['balance']
    d['balanced']=r*d['centered']+(1-r)*d['detail']
    configs={'wbRank':('centered',True,{}),'wbMix':('mixture',False,{}),'wbArea':('balanced',False,{})}
    if approve:
        target=sys.argv[1];rank=bool(int(sys.argv[2]))
        configs={'wbNoTime':(target,rank,dict(tie='timeless')),'wbNoSource':(target,rank,dict(tie='sourceless')),
                 'wbNatural':(target,rank,dict(perturb=False)),'wbFixed':(target,rank,dict(tie='flat')),
                 'wbCheck':(target,rank,dict(development=True))}
    for k,(target,rank,cfg) in configs.items():
        inp=dict(d,y=d[target],H=d['H']*(r[:,None] if rank else 1))
        bank['params'][k],bank['stats'][k]=solve(inp,**cfg)
        bank['params'][k].update(byRank=rank,response=target)
    p.with_suffix('.tmp').write_text(json.dumps(bank,separators=(',',':'),allow_nan=False));p.with_suffix('.tmp').replace(p)
    print(tag,round(time.monotonic()-tic,2),*[round(bank['stats'][k]['objective']-bank['stats'][k]['initial'],4)for k in configs],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(6)as pool:
        list(pool.map(lambda st:population(st,len(sys.argv)>1),[(s,t)for s in SCENES for t in FIELDS]))
