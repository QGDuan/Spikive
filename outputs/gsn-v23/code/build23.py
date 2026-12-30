"""Instrument one extra tick after U22. Prefix calls remain identical for U21 and U22."""
from pathlib import Path
D=Path(__file__).resolve().parent
a=(D/'field22.cjs').read_text()
def patch(x,y):
    global a
    assert a.count(x)==1,x
    a=a.replace(x,y)
patch('  const b=Float64Array.from(coeff)',"""  const v23=option.startsWith('scale:');
  if(v23)net.table23=require('./visible.cjs').load(dir,n,sha,m);
  const b=Float64Array.from(coeff)""")
patch("const risk=option.split('-')[0]","const risk=option.split(':')[0].split('-')[0]")
patch('    orig.propagateMs+=performance.now()-begin;',"""    if(v23)require('./visible.cjs').feedback(net,m,dir,option.slice(6),
      {n,adj,c,p,f,seed,tm,silent,orig,cosine,pot,ep,en,rank0,scale,xyz,mx,my,mz,mass,K,b,seen});
    orig.propagateMs+=performance.now()-begin;""")
(D/'field23.cjs').write_text(a)
