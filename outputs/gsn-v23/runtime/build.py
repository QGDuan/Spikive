"""Rebind only the existing native traversal. The U23 controller remains identical."""
from pathlib import Path
r=Path(__file__).resolve().parent
p=(r.parent/'code/field23.cjs').read_text()
for k,v in (('./prior.cjs','../code/prior.cjs'),('./base22.cjs','../../gsn-v22/runtime/nativebase.cjs'),('./visible.cjs','../code/visible.cjs')):
    assert k in p
    p=p.replace(k,v)
(r/'nativefield.cjs').write_text(p)

# Optional fused moments and sorting. The reference code remains available.
import subprocess
subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-fPIC','-fno-fast-math','-Wall','-Wextra',
                '-shared','-I/usr/include/node',r/'optics.cpp','-o',r/'optics.node'],check=True)
s=(r.parent/'recheck/code/visible.cjs').read_text()
s=s.replace("const NV=15","const op=require('./optics.node');\nconst NV=15")
s=s.replace('function describe(ledger,opt)','function describe(ledger,opt,beta)')
s=s[:s.index('  const ids=new Int32Array(M)')]+"""
  const ids=new Int32Array(M),x=new Float64Array(M),importance=new Float64Array(M);
  op.score(Uint32Array.of(n,seed,M),c,p,f,seen,adj,tm,Float64Array.of(rank0,broad,mx,my,mz,scale,size,viewTotal,b[39],b[40]),
      cosine,pot,ep,en,xyz,mass,active,byGroup,root,opt.mass,opt.sum,opt.freq,view,coef,Float64Array.from(beta),x,importance,ids);
"""+s[s.index('  return {x,ids,importance,active,size};'):]
s=s[:s.index('  const {x,ids,importance,active,size}=describe')]+"""
  assert.ok(!m.collect23 && arm.startsWith('Optical/jac'));
  const {x,ids,importance,active,size}=describe(ledger,net.table23,m.fit23.fits.Optical.params[0]);
"""+s[s.index('  return apply(net,ledger,'):]
s=s.replace("let z=0;for(let k=0;k<b.length;k++)z+=x[r*D+k]*b[k];","const z=x[r];")
s=s.replace("order.sort((a,b)=>score[b]-score[a]||active[ids[b]]-active[ids[a]]||ids[a]-ids[b]);","op.order(Uint32Array.of(n,N,available),order,score,ids,active);")
(r/'fast.cjs').write_text(s)
(r/'fastfield.cjs').write_text(p.replace('../code/visible.cjs','./fast.cjs'))
for folder,name in [('recheck','scale'),('confirm','pair')]:
    s=(r.parent/folder/'code/field23.cjs').read_text()
    s=s.replace('../../code/base22.cjs','../../gsn-v22/runtime/nativebase.cjs').replace('../../code/prior.cjs','../code/prior.cjs')
    (r/(name+'field.cjs')).write_text(s.replace('./visible.cjs','../'+folder+'/code/visible.cjs'))


pc=r.parent/'peer/code'
ct=(pc/'connected.cjs').read_text()
# Identical applied decision and filter; the fused backend returns raw scores to apply().
q=(r/'fast.cjs').read_text().replace("mode==='exposure'","(mode==='exposure'||mode==='path')")
q=q.rstrip()[:-1]+"\n  if(mode==='path')filterPath(net,ledger,ids,importance,score,scaleS);\n}\n"+ct
(r/'fastP.cjs').write_text(q)
(r/'fastPfield.cjs').write_text(p.replace('../code/visible.cjs','./fastP.cjs'))
(r/'peerfield.cjs').write_text((r/'scalefield.cjs').read_text().replace('../recheck/code/','../peer/code/'))

