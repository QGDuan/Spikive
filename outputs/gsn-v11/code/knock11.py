from pathlib import Path
Z=Path(__file__).resolve().parents[1]
s=(Z/'code/spikebench11.cjs').read_text().replace("'./q3.js'","'./spike11.js'")
s=s.replace("  const sha=hash(bytes(f));","""  const control=mode;
  if(control==='permutation'){
    const copy=f.slice();
    for(let ix=0;ix<n;ix++) for(let k=0;k<32;k++) f[ix*32+k]=copy[(n-1-ix)*32+k];
  }
  const sha=hash(bytes(f));""")
s=s.replace('net=makePure11({n,xyz,adj,codes,W,A,V,kind}',"""net=(control==='local'?require('./p11bidirect.js').makePure11:control==='noKey'?require('./remove11.js').makePure11:control==='flat'?require('./equal11.js').makePure11:control==='noHistory'?require('./blank11.js').makePure11:makePure11)({n,xyz,adj,codes,W,A,V,kind}""")
(Z/'code/knock11.cjs').write_text(s)
s=(Z/'code/spike11.js').read_text()
assert 'd+=(1-dot(seed,j))/(1-threshold)'in s
(Z/'code/remove11.js').write_text(s.replace('d+=(1-dot(seed,j))/(1-threshold);',''))
(Z/'code/equal11.js').write_text(s.replace('Math.floor(4095*q)','4095'))
(Z/'code/blank11.js').write_text(s.replace('const r=V[i*K+codes[seed]]/255;','const r=1;'))
