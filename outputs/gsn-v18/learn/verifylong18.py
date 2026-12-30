from verify18 import *
def inspect(tag):
    r,baseline=pack(HERE/'models'/tag)
    d,current=pack(HERE/'long'/tag)
    assert d['source']==r['source'] and d['prefix']==r['packed']
    assert d['idx_5']==r['idx']==sha(baseline['codes'])
    assert r['history'][:-1]==d['history'][:5]
    assert d['history'][5]['explained']==r['history'][5]['explained']
    counts=d['change_5']
    for key,n in counts.items():
        assert np.count_nonzero(current[key]!=baseline[key])==n
    assert d['W']==sha(current['gain']) and d['spread']==sha(current['spread']) and d['delta']==sha(current['bias17'])
    z=current['codes'];z5=baseline['codes']
    assert np.array_equal(z>0,z5>0)
    m=np.bincount(z,minlength=K);m[0]=0
    assert z.dtype==np.uint16 and z.max()<K
    assert not current['bias17'].diagonal().any() and not current['scale'][m==0].any()
    for key in ['bias17','spread','gain']:
        w=current[key]
        assert not (w[m==0].any() or w[:,m==0].any())
        if key!='bias17':assert np.array_equal(w.diagonal(),(m>0)*255)
    assert (current['gain']>=current['spread']).all()
    h=d['history'];exp=np.array([v['explained']for v in h])
    assert np.all(np.diff(exp)>-1.e-5) and 6<=len(h)<=21
    last=h[-2]['moves']
    assert last==0 or len(h)==21
    return dict(scene=d['scene'],teacher=d['teacher'],n=len(z),valid=int((z>0).sum()),
                steps=len(h)-1,first_moves=h[0]['moves'],fifth_moves=h[4]['moves'],last_moves=last,
                moved_0_5=r['moved'],moved_0_20=d['moved'],moved_5_20=counts['codes'],changed_B=counts['bias17'],
                changed_gain=counts['gain'],changed_spread=counts['spread'],
                explain_0_5=exp[5]-exp[0],explain_5_20=exp[-1]-exp[5],last=exp[-1]-exp[-2],
                prefix=r['packed'],current=d['packed'])
if __name__=='__main__':
    cl=argparse.ArgumentParser()
    cl.add_argument('--save',action='store_true')
    args=cl.parse_args()
    rows=[inspect(p.stem)for p in sorted((HERE/'models').glob('*.npz'))]
    assert len(rows)==32 and len({r['current']for r in rows})==32
    path=HERE/'audit_long.csv'
    if args.save:
        with path.open('x',newline='')as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        with path.open()as f:data=list(csv.DictReader(f))
        assert len(data)==32
        for a,b in zip(rows,data):
            for k,v in a.items():assert str(v)==b[k]
    print('Verified 32 prefixes and continuation sets')
    print('min/max steps',min(r['steps']for r in rows),max(r['steps']for r in rows))
    print({k:sum(r[k]for r in rows)for k in ('valid','moved_0_5','moved_0_20','moved_5_20','fifth_moves','last_moves','changed_gain','changed_B')})
    print({k:np.mean([r[k]for r in rows])for k in ('explain_0_5','explain_5_20','last')})
